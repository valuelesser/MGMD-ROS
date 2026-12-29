#!/usr/bin/env bash
# Run in a clean Linux checkout inside mgmd-ros. No changes to the deployed demo.
set -eo pipefail
root=$(realpath "$(dirname "$0")/../../..")
runtime=${MGMD_RUNTIME:-$HOME/mgmd-demo}
work=$(mktemp -d /tmp/custom-cuda.XXXXXX)
echo "Experiment artifacts: $work" >&2
source "$runtime/project/scripts/showcase_env.sh"
export PYTHONPATH="$root:$work:$runtime/packages:$PYTHONPATH"
export LD_LIBRARY_PATH="$runtime/packages/tensorrt_libs:$LD_LIBRARY_PATH"
export LAD_TRT_ENGINE_DIR="$work/engines" MFE_CASE=score
mkdir "$work/engines"
cp "$runtime"/engines/fp16-o1-*.plan "$work/engines/"
cp "$runtime"/{score,edge,motion}.so "$work/"
cp "$root"/scripts/experiments/{lad_tensorrt/multi_ops,mfe_4k/mfe_experiment}.py "$work/"
cd "$root/scripts/experiments/custom_cuda"
for unit in engine ../lad_tensorrt/crop; do
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_86 -shared -Xcompiler=-fPIC "$unit.cu" -o "$work/${unit##*/}.so"
done
gcc -O2 -shared -fPIC "$root/scripts/resident_copy_audit.c" -ldl -o "$work/audit.so"
LD_PRELOAD="$work/audit.so" python3 verify.py "$runtime" "$work" "$@" 2>"$work/trace.log" || {
    tail -50 "$work/trace.log" >&2
    exit 1
}
cat "$work/summary.json"
