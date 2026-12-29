#!/usr/bin/env bash
# Build the default inference engine and its co-located sparse TF and MFE operators.
set -euo pipefail
root=$(realpath "$(dirname "$0")/../../..")
out=${1:-${MGMD_GPU_LIBRARY_DIR:-/tmp}}
mkdir -p "$out"
nvcc=${CUDA_HOME:-/usr/local/cuda}/bin/nvcc
flags=(-O3 -arch="${MGMD_CUDA_ARCH:-sm_86}" -shared -Xcompiler=-fPIC)
src="$root/scripts/experiments"
"$nvcc" "${flags[@]}" -rdc=true "$src/custom_cuda/engine.cu" -o "$out/mgmd-custom-cuda.so"
"$nvcc" "${flags[@]}" --fmad=false -DMGMD_SPARSE_ROWS "$root/mgmd_onnx/cuda_tf.cu" -o "$out/sparse.so"
for op in edge motion score; do
    "$nvcc" "${flags[@]}" -std=c++17 -I"$root/mgmd_onnx" "$src/mfe_4k/$op.cu" -o "$out/$op.so"
done
