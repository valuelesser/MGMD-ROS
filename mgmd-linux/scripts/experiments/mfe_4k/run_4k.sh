#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 || $# > 3 )); then
    echo "Usage: $0 RUNTIME {all|ard|08|30|58|63|70|cam3} [--no-preview]" >&2
    exit 2
fi

root=$(realpath "$1")
case $2 in
    all) clips=(08 30 58 63 70 cam3) ;;
    ard) clips=(08 30 58 63 70) ;;
    08|30|58|63|70|cam3) clips=("$2") ;;
    *) echo "Unknown 4K clip: $2" >&2; exit 2 ;;
esac
preview=1
if (( $# == 3 )); then
    [[ $3 == --no-preview ]] || exit 2
    preview=0
fi

project="$root/project"
experiment="$project/scripts/experiments/mfe_4k"
[[ -d $project ]]
mkdir -p "$root/logs"
exec 9>"$root/.replay.lock"
flock -n 9 || { echo "A replay is already using $root" >&2; exit 1; }
nodes="$project/ros1_ws/src/mav_tracker/mav_tracker_nodes"
install -m 755 "$project/scripts/experiments/hd_native/capture.py" "$nodes/scripts/custom_capture.py"
sed 's/type="cuda_pipeline_node.py"/type="custom_capture.py"/' "$nodes/launch/track_gpu.launch" > "$nodes/launch/custom_capture.launch"
unset MGMD_HD_PROFILE MFE_CASE
export ROS_LOG_DIR="$root/ros"
export MGMD_GPU_LIBRARY_DIR="$project/lib"
export MGMD_REPLAY_PORT="${MGMD_REPLAY_PORT:-11949}"
export ROS_MASTER_URI="http://127.0.0.1:$MGMD_REPLAY_PORT" ROS_IP=127.0.0.1
set +u
source "$project/scripts/showcase_env.sh"
set -u
if python3 -c 'import rosgraph, sys; sys.exit(0 if rosgraph.is_master_online() else 1)'; then
    echo "ROS master already in use: $ROS_MASTER_URI" >&2
    exit 1
fi
export DISPLAY="${DISPLAY:-127.0.0.1:47}" QT_X11_NO_MITSHM=1
unset MGMD_NVENC_PREVIEW_FIFO MGMD_NVENC_PREVIEW_TIMINGS
source "$experiment/preview/session.sh"
trap preview_cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if (( preview )); then
    preview_setup "$experiment/preview"
fi

for clip in "${clips[@]}"; do
    if [[ $clip == cam3 ]]; then
        source=dataset4-cam3
        video=${MGMD_CAM3_VIDEO:-/tmp/mgmd-cam3-20261130.mp4}
        export MGMD_REPLAY_RATE=21.237425992112644
    else
        source="phantom$clip"
        video="${MGMD_4K_VIDEO_PREFIX:-/tmp/mgmd-ard-30-phantom}$clip.mp4"
        export MGMD_REPLAY_RATE=29.97002997002997
    fi
    test -s "$video"
    label="$source-live"
    if (( ! preview )); then label+="-headless"; fi
    stem="$root/logs/$label"
    if (( preview )); then
        preview_start "$experiment/preview" "$root" "$stem" "$video"
    fi
    echo "Running $label"
    export MGMD_CAPTURE="$stem.json"
    roslaunch -p "$MGMD_REPLAY_PORT" mav_tracker_nodes custom_capture.launch \
        "video:=$video" "rate:=$MGMD_REPLAY_RATE" realtime:=true preview:=false rqt:=false \
        profile_mfe:=false warmup_frames:=12 > "$stem.log" 2>&1
    grep -E 'Custom CUDA (FP16/FP32|FP32):' "$stem.log"
    grep 'GPU summary:' "$stem.log"
    grep -q 'process has finished cleanly' "$stem.log"
    test -s "$MGMD_CAPTURE"
    if grep -q 'Traceback' "$stem.log"; then exit 1; fi
    if (( preview )); then
        preview_finish
        python3 "$experiment/preview/summary.py" "$stem" "$source" "$MGMD_REPLAY_RATE"
    fi
done
