#!/usr/bin/env bash
# Run in a clean Linux checkout inside mgmd-ros. No changes to the deployed demo.
set -eo pipefail
root=$(realpath "$(dirname "$0")/../../..")
runtime=${MGMD_RUNTIME:-$HOME/mgmd-demo}
work=$(mktemp -d /tmp/custom-cuda.XXXXXX)
echo "Experiment artifacts: $work" >&2
source "$runtime/project/scripts/showcase_env.sh"
export PYTHONPATH="$root:$work:$runtime/packages:$PYTHONPATH"
export LD_LIBRARY_PATH="$runtime/packages/tensorrt_libs:$LD_LIBRARY_PATH"
export MFE_CASE=score
cp "$runtime"/{score,edge,motion}.so "$work/"
cp "$root"/scripts/experiments/{lad_tensorrt/multi_ops,mfe_4k/mfe_experiment}.py "$work/"
cd "$root/scripts/experiments/custom_cuda"
build() {
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_86 -rdc=true -shared -Xcompiler=-fPIC "$1.cu" -o "$work/${1##*/}.so"
}
build engine
if [[ ${1:-} == ros || ${1:-} == ros-test ]]; then
    mode=$1
    shift
    export ROS_PACKAGE_PATH="$root/ros1_ws/src:$ROS_PACKAGE_PATH"
    export MGMD_GPU_LIBRARY_DIR="$runtime/project/lib" ROS_LOG_DIR="$work/ros"
    export ROS_IP=127.0.0.1 ROS_MASTER_URI="http://127.0.0.1:${MGMD_REPLAY_PORT:-11964}"
    if python3 -c 'import rosgraph, sys; sys.exit(0 if rosgraph.is_master_online() else 1)'; then
        echo "Replay port already in use: $ROS_MASTER_URI" >&2
        exit 1
    fi
    cmd=(roslaunch -p "${MGMD_REPLAY_PORT:-11964}" mav_tracker_nodes track_gpu.launch
         "custom_cuda_library:=$work/engine.so" "tf_library:=$runtime/sparse.so"
         preview:=false rqt:=false profile_mfe:=false warmup_frames:=12)
    if [[ $mode == ros-test ]]; then
        exec python3 ros_test.py "$work" "${cmd[@]}"
    fi
    exec "${cmd[@]}" "$@"
fi
export LAD_TRT_ENGINE_DIR="$work/engines"
mkdir "$work/engines"
cp "$runtime"/engines/fp16-o1-*.plan "$work/engines/"
build ../lad_tensorrt/crop
if [[ ${1:-} == pair ]]; then
    export MGMD_LAD_PRECISION=fp16
    python3 suite.py "$runtime" "$work" hd phantom30 --pair-fp32
    python3 suite.py "$runtime" "$work" 4k phantom70 --pair-fp32
    exit 0
fi
if [[ ${1:-} == suite ]]; then
    shift
    for resolution in hd 4k; do
        python3 suite.py "$runtime" "$work" "$resolution" "$@"
    done
    if (( $# == 0 )); then python3 report.py "$work" > "$work/suite.json"; fi
    exit 0
fi
gcc -O2 -shared -fPIC "$root/scripts/resident_copy_audit.c" -ldl -o "$work/audit.so"
LD_PRELOAD="$work/audit.so" python3 verify.py "$runtime" "$work" "$@" 2>"$work/trace.log" || {
    tail -50 "$work/trace.log" >&2
    exit 1
}
cat "$work/summary.json"
