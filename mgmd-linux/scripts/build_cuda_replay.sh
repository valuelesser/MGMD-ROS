#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cuda=${CUDA_HOME:-/usr/local/cuda}
output=${MGMD_GPU_LIBRARY_DIR:-/tmp}
flags=(-O3 -arch="${MGMD_CUDA_ARCH:-sm_86}" -shared -Xcompiler=-fPIC)
mkdir -p "$output"

"$cuda/bin/nvcc" "${flags[@]}" --fmad=false \
    "$root/mgmd_onnx/cuda_tf.cu" -o "$output/mgmd-tf-g3.so"
"$cuda/bin/nvcc" "${flags[@]}" \
    "$root/mgmd_onnx/cuda_buf_ccl.cu" -o "$output/mgmd-buf-ccl.so"
"$cuda/bin/nvcc" "${flags[@]}" --fmad=false \
    "$root/mgmd_onnx/resident_ops.cu" -o "$output/mgmd-all-in-gpu.so"
"$cuda/bin/nvcc" "${flags[@]}" \
    "$root/mgmd_onnx/cuda_gray.cu" -o "$output/mgmd-mfe-gray.so"
"$cuda/bin/nvcc" "${flags[@]}" --fmad=false \
    "$root/mgmd_onnx/cuda_motion.cu" -o "$output/mgmd-mfe-motion.so"
bash "$root/scripts/experiments/custom_cuda/build.sh" "$output"
