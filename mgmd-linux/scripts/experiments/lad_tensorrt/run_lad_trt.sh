#!/usr/bin/env bash
set -euo pipefail

root=$1
project=$2
video=$3
backend=$4
mode=$5
label=$6
case "$mode" in
    smoke) limit=32; realtime=false ;;
    sample) limit=202; realtime=false ;;
    full) limit=0; realtime=false ;;
    live) limit=0; realtime=true ;;
    *) exit 2 ;;
esac

cd "$project"
set +u
source scripts/showcase_env.sh
set -u
mkdir -p "$root/engines" "$root/logs"
export LAD_TRT_ENGINE_DIR="$root/engines"
export LAD_BENCH_BACKEND="$backend"
export LAD_BENCH_DETECTIONS="$root/logs/$label.json"
export MGMD_GPU_LIBRARY_DIR="${MGMD_GPU_LIBRARY_DIR:-$PWD/lib}"
export ROS_MASTER_URI=http://127.0.0.1:${MGMD_REPLAY_PORT:-11867} ROS_IP=127.0.0.1
export PYTHONPATH="$root:$root/packages:$PYTHONPATH"
export LD_LIBRARY_PATH="$root/packages/tensorrt_libs:$LD_LIBRARY_PATH"

nodes=ros1_ws/src/mav_tracker/mav_tracker_nodes
install -m 755 "$root/bench_lad_trt.py" "$nodes/scripts/bench_lad_trt.py"
sed 's/type="cuda_pipeline_node.py"/type="bench_lad_trt.py"/' \
    "$nodes/launch/track_gpu.launch" > "$nodes/launch/bench_lad_trt.launch"
log="$root/logs/$label.log"
tf_library="$project/lib/mgmd-tf-g3.so"
if [[ ${MULTI_VARIANT:-base} == tf || ${MULTI_VARIANT:-base} == mfe ]]; then
    tf_library="$root/sparse.so"
fi
roslaunch -p "${MGMD_REPLAY_PORT:-11867}" mav_tracker_nodes bench_lad_trt.launch "video:=$video" \
    "tf_library:=$tf_library" \
    "limit:=$limit" "realtime:=$realtime" "rate:=${MGMD_REPLAY_RATE:-29.97002997002997}" \
    compute_lanes:=1 resident_split_head:=true \
    "enable_lac:=${MGMD_ENABLE_LAC:-true}" "enable_lad:=${MGMD_ENABLE_LAD:-true}" \
    "lad_batch:=${MGMD_ENABLE_LAD:-true}" "lad_graph:=${MGMD_ENABLE_LAD:-true}" \
    profile_mfe:=false warmup_frames:=12 preview:=false rqt:=false > "$log" 2>&1
grep -E 'backend=|LAD TensorRT|GPU summary:|GPU stages' "$log"
grep -q 'GPU summary:' "$log"
grep -q 'process has finished cleanly' "$log"
test -s "$LAD_BENCH_DETECTIONS"
if grep -q 'Traceback' "$log"; then exit 1; fi
