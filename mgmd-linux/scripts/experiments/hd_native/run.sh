#!/usr/bin/env bash
set -eo pipefail
if (( $# < 1 )); then
    echo "Usage: $0 RUNTIME [--baseline|--tensorrt] [VIDEO ...]" >&2
    exit 2
fi
root=$(realpath "$1")
manifest=$(realpath "$(dirname "$0")/manifest.tsv")
shift
profile=custom
case ${1:-} in
    --baseline) profile=baseline; shift ;;
    --tensorrt) profile=optimized; shift ;;
esac
for name in "$@"; do
    if ! grep -Fqx "$name" < <(cut -f1 "$manifest"); then
        echo "Unknown ARD-MAV test video: $name" >&2
        exit 2
    fi
done
project="$root/project"
cd "$project"
source scripts/showcase_env.sh
preview="$project/scripts/experiments/mfe_4k/preview"
source "$preview/session.sh"
logs="$root/logs"
if [[ $profile == baseline ]]; then logs="$root/logs-baseline"; fi
if [[ $profile == optimized ]]; then logs="$root/logs-tensorrt"; fi
mkdir -p "$logs"
exec 9>"$root/.hd-replay.lock"
flock -n 9 || { echo "A replay is already using $root" >&2; exit 1; }
export MGMD_GPU_LIBRARY_DIR="$project/lib" ROS_LOG_DIR="$root/ros"
port="${MGMD_REPLAY_PORT:-11953}"
export ROS_MASTER_URI="http://127.0.0.1:$port" ROS_IP=127.0.0.1
if python3 -c 'import rosgraph, sys; sys.exit(0 if rosgraph.is_master_online() else 1)'; then
    echo "ROS master already in use: $ROS_MASTER_URI" >&2
    exit 1
fi
unset MGMD_NVENC_PREVIEW_FIFO MGMD_NVENC_PREVIEW_TIMINGS MGMD_ASYNC_PREVIEW MFE_CASE
export MGMD_HD_PROFILE="$profile"
experiments="$project/scripts/experiments"
options=()
if [[ $profile != custom ]]; then options+=(legacy_comparison:=true); fi
if [[ $profile == optimized ]]; then
    for asset in crop.so sparse.so edge.so motion.so score.so; do
        if [[ ! -s $root/$asset ]]; then
            echo "Missing 4K optimization library: $root/$asset" >&2
            exit 1
        fi
    done
    install -m 644 "$experiments/lad_tensorrt/multi_ops.py" "$experiments/mfe_4k/mfe_experiment.py" "$root"
    mkdir -p "$root/engines"
    export PYTHONPATH="$root:$root/packages:$PYTHONPATH"
    export LD_LIBRARY_PATH="$root/packages/tensorrt_libs:$LD_LIBRARY_PATH"
    export LAD_TRT_ENGINE_DIR="$root/engines" MFE_CASE=score
    options+=("tf_library:=$root/sparse.so" lad_batch:=true)
fi
preview_setup "$preview"
trap preview_cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
nodes=ros1_ws/src/mav_tracker/mav_tracker_nodes
install -m 755 scripts/experiments/hd_native/capture.py "$nodes/scripts/hd_native_capture.py"
sed 's/type="cuda_pipeline_node.py"/type="hd_native_capture.py"/' "$nodes/launch/track_gpu.launch" > "$nodes/launch/hd_native_capture.launch"
while IFS=$'\t' read -r name rate leading frames; do
    if (( $# )) && [[ " $* " != *" $name "* ]]; then continue; fi
    video="${MGMD_HD_VIDEO_DIR:-/data/videos}/$name.mp4"
    test -s "$video"
    stem="$logs/$name"
    export MGMD_CAPTURE="$stem.json"
    preview_start "$preview" "$root" "$stem" "$video" "$leading"
    rate=$MGMD_REPLAY_RATE
    echo "START $profile $name rate=$rate leading=$leading frames=$frames"
    timeout 210 roslaunch -p "$port" mav_tracker_nodes hd_native_capture.launch \
        "video:=$video" "rate:=$rate" "decoder_leading_frames:=$leading" "limit:=$frames" \
        realtime:=true preview:=false rqt:=false "${options[@]}" \
        profile_mfe:=false warmup_frames:=12 < /dev/null > "$stem.log" 2>&1
    if grep -Eq 'Traceback|process has died|CUDA TF failed' "$stem.log"; then tail -35 "$stem.log" >&2; exit 1; fi
    test -s "$MGMD_CAPTURE"
    if [[ $profile == custom ]]; then grep -E 'Custom CUDA (FP16/FP32|FP32):' "$stem.log"; fi
    grep -q 'process has finished cleanly' "$stem.log"
    grep "GPU summary: read=$frames " "$stem.log"
    preview_finish
    python3 "$preview/summary.py" "$stem" "$name" "$rate" > /dev/null
done < "$manifest"
