#!/usr/bin/env bash
# Run in a fresh §8 workspace with the updated project sources.
set -euo pipefail
cd "$(dirname "$0")"
export DISPLAY=127.0.0.1:47 QT_X11_NO_MITSHM=1 MGMD_REPLAY_RATE=30.0 MULTI_VARIANT=tf MFE_CASE=solve
xdpyinfo >/dev/null
sed -i 's/\r$//' project/ros1_ws/src/mav_tracker/mav_tracker_nodes/scripts/qt_preview.py
sed -e 's/rate:=29.97002997002997/rate:=30.0/' \
    -e 's/preview:=false rqt:=false/preview:=true rqt:=true viewer:=qt/' run_lad_trt.sh > live30-qt.sh
mkdir -p logs
for clip in 08 63 30 58 70; do
    order=(0 1)
    if [[ $clip == 63 || $clip == 58 ]]; then order=(1 0); fi
    for mode in "${order[@]}"; do
        export MGMD_ASYNC_PREVIEW=$mode
        label=clean-thread$mode-$clip
        echo "Starting $label"
        bash live30-qt.sh "$PWD" "$PWD/project" "/tmp/mgmd-ard-30-phantom$clip.mp4" trt live "$label"
        grep -q 'Qt preview summary:' "logs/$label.log"
        grep -E 'Qt preview summary:|GPU async preview' "logs/$label.log"
    done
done
