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
trt="$project/scripts/experiments/lad_tensorrt"
[[ -d $project && -d $root/packages && -d $root/engines ]]
mkdir -p "$root/logs"
exec 9>"$root/.replay.lock"
flock -n 9 || { echo "A replay is already using $root" >&2; exit 1; }
# The two experiment modules resolve their shared libraries beside their Python files.
install -m 644 "$trt/bench_lad_trt.py" "$trt/multi_ops.py" "$experiment/mfe_experiment.py" "$root"
export MULTI_VARIANT=tf MFE_CASE=score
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
viewer=
fifo_dir=
cleanup() {
    if [[ -n $viewer ]]; then
        kill -TERM "$viewer" 2>/dev/null || true
        for attempt in {1..10}; do
            if ! kill -0 "$viewer" 2>/dev/null; then break; fi
            sleep .1
        done
        kill -KILL "$viewer" 2>/dev/null || true
        wait "$viewer" 2>/dev/null || true
    fi
    if [[ -n $fifo_dir ]]; then
        rm -f -- "$fifo_dir/preview.fifo"
        rmdir -- "$fifo_dir"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if (( preview )); then
    xdpyinfo >/dev/null
    for binary in encode.so viewer.so; do
        test -s "$experiment/preview/$binary" || {
            echo "Build $experiment/preview/$binary with build_native.sh" >&2
            exit 1
        }
    done
    export PYTHONPATH="$experiment/preview:${PYTHONPATH:-}"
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
        fifo_dir=$(mktemp -d "$root/.preview.XXXXXX")
        fifo="$fifo_dir/preview.fifo"
        mkfifo "$fifo"
        export MGMD_NVENC_PREVIEW_FIFO="$fifo" MGMD_NVENC_PREVIEW_TIMINGS="$stem-encode.json"
        /usr/bin/python3 "$experiment/preview/viewer.py" "$fifo" "$stem-viewer.json" auto-close \
            > "$stem-viewer.log" 2>&1 &
        viewer=$!
    fi
    echo "Running $label"
    bash "$trt/run_lad_trt.sh" "$root" "$project" "$video" trt live "$label"
    if (( preview )); then
        for attempt in {1..40}; do
            if ! kill -0 "$viewer" 2>/dev/null; then break; fi
            sleep .25
        done
        if kill -0 "$viewer" 2>/dev/null; then
            echo "Qt viewer did not finish after the NVENC stream closed" >&2
            exit 1
        fi
        wait "$viewer"
        viewer=
        rm -f -- "$fifo"
        rmdir -- "$fifo_dir"
        fifo_dir=
        python3 "$experiment/preview/summary.py" "$stem" "$source" "$MGMD_REPLAY_RATE"
    fi
done
