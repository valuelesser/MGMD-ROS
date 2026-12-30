#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 )); then
    echo "Usage: $0 RUNTIME {all|ard|08|30|58|63|70|cam3} [--no-lac] [--no-lad] [--no-preview]" >&2
    exit 2
fi

root=$(realpath "$1")
case $2 in
    all) clips=(08 30 58 63 70 cam3) ;;
    ard) clips=(08 30 58 63 70) ;;
    08|30|58|63|70|cam3) clips=("$2") ;;
    *) echo "Unknown 4K clip: $2" >&2; exit 2 ;;
esac
source "$root/project/scripts/experiments/replay_options.sh"
replay_options "${@:3}"
if (( ${#replay_clips[@]} )); then echo "Only one 4K clip selector is allowed" >&2; exit 2; fi

project="$root/project"
experiment="$project/scripts/experiments/mfe_4k"
trt="$project/scripts/experiments/lad_tensorrt"
[[ -d $project && -d $root/packages && -d $root/engines ]]
mkdir -p "$root/logs"
exec 9>"$root/.replay.lock"
flock -n 9 || { echo "A replay is already using $root" >&2; exit 1; }
# The two experiment modules resolve their shared libraries beside their Python files.
install -m 644 "$trt/bench_lad_trt.py" "$trt/multi_ops.py" "$experiment/mfe_experiment.py" "$root"
export MULTI_VARIANT=tf MFE_CASE=score
# Only the paired benchmark requests host-side scheduling for its reference run.
if [[ ${MGMD_TRT_REFERENCE:-0} == 1 ]]; then
    unset MGMD_CONDITIONAL_GRAPH
else
    export MGMD_CONDITIONAL_GRAPH="${MGMD_CONDITIONAL_GRAPH:-$root/graph.so}"
    test -s "$MGMD_CONDITIONAL_GRAPH" || {
        echo "Missing conditional graph library. Run prepare_gpu_replay.sh with CUDA 12.4." >&2
        exit 1
    }
fi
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

if (( preview_enabled )); then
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
    label="$source-live$replay_suffix"
    stem="$root/logs/$label"
    if (( preview_enabled )); then
        preview_start "$experiment/preview" "$root" "$stem" "$video"
    fi
    echo "Running $label"
    bash "$trt/run_lad_trt.sh" "$root" "$project" "$video" trt live "$label"
    if (( preview_enabled )); then
        preview_finish
        python3 "$experiment/preview/summary.py" "$stem" "$source" "$MGMD_REPLAY_RATE"
    fi
done
