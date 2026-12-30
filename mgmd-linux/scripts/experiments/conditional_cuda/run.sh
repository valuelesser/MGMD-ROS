#!/usr/bin/env bash
# Run inside mgmd-ros. Use a scratch runtime because the existing replay launcher
# installs scripts into project/ros1_ws and writes logs under the runtime root.
set -eo pipefail
root=$(realpath "$(dirname "$0")/../../..")
runtime=${MGMD_RUNTIME:-$HOME/mgmd-demo}
cuda=${MGMD_GRAPH_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}
work=$(mktemp -d /tmp/mgmd-conditional.XXXXXX)
echo "Results $work"
unset MGMD_CONDITIONAL_GRAPH
mkdir "$work/engines"
cp "$runtime"/engines/fp16-o1-*.plan "$work/engines/"
cp -L "$runtime"/{sparse,crop,score,edge,motion}.so "$work/"
cp "$root"/scripts/experiments/{lad_tensorrt/multi_ops,mfe_4k/mfe_experiment}.py "$work/"
"$cuda/bin/nvcc" -std=c++17 -arch=sm_86 -O3 -rdc=true -shared -Xcompiler=-fPIC \
    -L"$cuda/lib" "$root/scripts/experiments/conditional_cuda/graph.cu" -o "$work/graph.so"

case ${1:-verify} in
    verify)
        source "$root/scripts/showcase_env.sh"
        export PYTHONPATH="$root:$work:$runtime/packages:$PYTHONPATH"
        export LD_LIBRARY_PATH="$runtime/packages/tensorrt_libs:$LD_LIBRARY_PATH"
        export MFE_CASE=score LAD_TRT_ENGINE_DIR="$work/engines"
        gcc -O2 -shared -fPIC "$root/scripts/resident_copy_audit.c" -ldl -o "$work/audit.so"
        for clip in phantom30 phantom08; do
            LD_PRELOAD="$work/audit.so" python3 "$root/scripts/experiments/conditional_cuda/verify.py" \
                "$runtime" "$work" "$clip" 2>"$work/$clip.log" || {
                    tail -30 "$work/$clip.log" >&2
                    exit 1
                }
        done
        ;;
    preview)
        mkdir -p "$work/project/ros1_ws"
        cp -a "$root"/{scripts,mgmd,mgmd_onnx,configs} "$work/project/"
        cp -a "$root/ros1_ws/src" "$work/project/ros1_ws/"
        cp -aL "$runtime/project/lib" "$work/project/"
        ln -s "$runtime/packages" "$work/packages"
        exp="$work/project/scripts/experiments/mfe_4k"
        cp -L "$runtime/project/scripts/experiments/mfe_4k/preview/"{encode,viewer}.so "$exp/preview/"
        export MGMD_REPLAY_PORT=${MGMD_REPLAY_PORT:-11978}
        for variant in baseline conditional; do
            export MGMD_TRT_REFERENCE=0
            if [[ $variant == baseline ]]; then export MGMD_TRT_REFERENCE=1; fi
            bash "$exp/run_4k.sh" "$work" 08
            cp "$work/logs/phantom08-live-summary.json" "$work/$variant.json"
            cp "$work/logs/phantom08-live.log" "$work/$variant.log"
        done
        grep -q 'Conditional CUDA Graph:' "$work/conditional.log"
        ;;
    *) echo "Expected verify or preview" >&2; exit 2 ;;
esac
