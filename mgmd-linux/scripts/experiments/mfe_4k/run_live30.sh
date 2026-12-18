#!/usr/bin/env bash
# Run inside the isolated SPEC-MFE-4K-CUDA replay workspace.
set -euo pipefail
cd "$(dirname "$0")"
export MULTI_VARIANT=tf MFE_CASE=solve DISPLAY=127.0.0.1:47 QT_X11_NO_MITSHM=1 MGMD_REPLAY_RATE=30.0
xdpyinfo >/dev/null
sed -i 's/\r$//' project/ros1_ws/src/mav_tracker/mav_tracker_nodes/scripts/qt_preview.py
for view in qt plain; do
    clips=(08 63 30 58 70)
    flags="preview:=true rqt:=true viewer:=qt"
    if [[ $view == plain ]]; then
        clips=(63 08)
        flags="preview:=false rqt:=false"
    fi
    sed -e 's/rate:=29.97002997002997/rate:=30.0/' \
        -e "s/preview:=false rqt:=false/$flags/" run_lad_trt.sh > "live30-$view.sh"
    for c in "${clips[@]}"; do
        label="wsl30-$view-$c"
        if [[ ${RESUME_08:-0} == 1 && $label == wsl30-qt-08 ]]; then continue; fi
        echo "$label"
        bash "live30-$view.sh" "$PWD" "$PWD/project" "/tmp/mgmd-ard-30-phantom$c.mp4" trt live "$label"
        if grep -q 'exit code' "logs/$label.log"; then exit 1; fi
        if [[ $view == qt ]]; then grep -q 'Qt preview summary' "logs/$label.log"; fi
        grep -E 'GPU (preview summary|output interval|frame latency)|Qt preview summary' "logs/$label.log"
    done
done
