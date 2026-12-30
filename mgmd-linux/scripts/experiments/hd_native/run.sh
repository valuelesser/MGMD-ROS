#!/usr/bin/env bash
set -eo pipefail
if (( $# < 1 )); then
    echo "Usage: $0 RUNTIME [--baseline] [VIDEO ...] [--no-lac] [--no-lad] [--no-preview]" >&2
    exit 2
fi
root=$(realpath "$1")
manifest=$(realpath "$(dirname "$0")/manifest.tsv")
shift
profile=optimized
if [[ ${1:-} == --baseline ]]; then
    profile=baseline
    shift
fi
source "$root/project/scripts/experiments/replay_options.sh"
replay_options "$@"
set -- "${replay_clips[@]}"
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
tf_library="$project/lib/mgmd-tf-g3.so"
lad_batch=false
if [[ $profile == optimized ]]; then
    export MGMD_CONDITIONAL_GRAPH="${MGMD_CONDITIONAL_GRAPH:-$root/graph.so}"
    test -s "$MGMD_CONDITIONAL_GRAPH" || {
        echo "Missing conditional graph library. Run prepare_gpu_replay.sh with CUDA 12.4." >&2
        exit 1
    }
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
    tf_library="$root/sparse.so"
    lad_batch=$MGMD_ENABLE_LAD
else
    # The explicit --baseline profile remains the historical ORT comparison.
    unset MGMD_CONDITIONAL_GRAPH
fi
if (( preview_enabled )); then preview_setup "$preview"; fi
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
    stem="$logs/$name$replay_suffix"
    export MGMD_CAPTURE="$stem.json"
    if (( preview_enabled )); then
        preview_start "$preview" "$root" "$stem" "$video" "$leading"
        rate=$MGMD_REPLAY_RATE
    fi
    echo "START $profile $name rate=$rate leading=$leading frames=$frames"
    timeout 210 roslaunch -p "$port" mav_tracker_nodes hd_native_capture.launch \
        "video:=$video" "rate:=$rate" "decoder_leading_frames:=$leading" "limit:=$frames" \
        realtime:=true preview:=false rqt:=false compute_lanes:=1 "lad_batch:=$lad_batch" "tf_library:=$tf_library" \
        "enable_lac:=$MGMD_ENABLE_LAC" "enable_lad:=$MGMD_ENABLE_LAD" "lad_graph:=$MGMD_ENABLE_LAD" \
        profile_mfe:=false warmup_frames:=12 < /dev/null > "$stem.log" 2>&1
    if grep -Eq 'Traceback|process has died|CUDA TF failed' "$stem.log"; then tail -35 "$stem.log" >&2; exit 1; fi
    test -s "$MGMD_CAPTURE"
    grep "GPU summary: read=$frames " "$stem.log"
    if (( preview_enabled )); then
        preview_finish
        python3 "$preview/summary.py" "$stem" "$name" "$rate" > /dev/null
    fi
done < "$manifest"
