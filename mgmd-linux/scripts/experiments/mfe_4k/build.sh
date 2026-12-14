#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for src in "$@"; do
    /usr/local/cuda/bin/nvcc -std=c++17 -O3 -arch=sm_86 -shared -Xcompiler -fPIC \
        -Iproject/mgmd_onnx "$src.cu" -o "$src.tmp.so"
    mv "$src.tmp.so" "$src.so"
done
if ! grep -q 'import mfe_experiment' bench_lad_trt.py; then
    sed -i '/^        install(variant)$/a\        import mfe_experiment\n        mfe_experiment.install()' bench_lad_trt.py
fi
