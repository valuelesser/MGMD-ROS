#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
project=$1
videos=$2
mode=$3
run_clip() {
    local clip=$1 variant=$2 label=$3
    MULTI_VARIANT="$variant" bash "$root/run_lad_trt.sh" "$root" "$project" \
        "$videos/mgmd-ard-30-phantom$clip.mp4" trt "$mode" "$label"
}

if [[ $mode == sample ]]; then
    for variant in base lac crop tf mfe; do
        clips=(08 30 58 63 70)
        if [[ $variant == lac || $variant == tf ]]; then clips=(70 63 58 30 08); fi
        for clip in "${clips[@]}"; do
            run_clip "$clip" "$variant" "$variant-$clip"
        done
    done
elif [[ $mode == full ]]; then
    for clip in 08 63 30 58 70; do
        order=(base tf)
        if [[ $clip == 63 || $clip == 58 ]]; then order=(tf base); fi
        for variant in "${order[@]}"; do
            run_clip "$clip" "$variant" "full-$variant-$clip"
        done
    done
else
    exit 2
fi
