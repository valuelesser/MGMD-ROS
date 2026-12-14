#!/usr/bin/env bash
# Run in an isolated copy of the §8.2 TensorRT workspace.
set -euo pipefail
cd "$(dirname "$0")"
export MULTI_VARIANT=tf
for v in "$@"; do
    export MFE_CASE=$v
    clips=(08 63 30 58 70)
    if [[ $v == edge || $v == pack || $v == score ]]; then clips=(70 58 30 63 08); fi
    for c in "${clips[@]}"; do
        echo "Running $v $c"
        bash run_lad_trt.sh "$PWD" "$PWD/project" "/tmp/mgmd-ard-30-phantom$c.mp4" trt full "full-$v-$c"
    done
done
