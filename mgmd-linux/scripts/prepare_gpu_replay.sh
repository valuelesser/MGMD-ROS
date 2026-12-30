#!/usr/bin/env bash
# Run in a fresh git archive of mgmd-linux and the Cam3 label file, inside mgmd-ros.
set -euo pipefail
if (( $# != 1 )); then
    echo "Usage: bash prepare_gpu_replay.sh EXISTING_GPU_RUNTIME" >&2
    exit 2
fi

assets=$(realpath -e "$1")
project=$(realpath "$(dirname "$0")/..")
runtime=$(dirname "$project")
labels=tracking/data_derived/gt/D4_cam3.csv
if [[ -e $runtime/.git || -e $runtime/project || -L $runtime/project || -e $project/lib ]]; then
    echo "Use a fresh, extracted release directory outside your Git checkout." >&2
    exit 1
fi
for path in "$runtime/$labels" "$project/outputs/lad_320_predonly.onnx" \
            "$project/outputs/lad_trt_fp16.engine" "$assets"/{crop,edge,motion,score,sparse}.so \
            "$assets"/project/lib/mgmd-{all-in-gpu,buf-ccl,mfe-gray,mfe-motion,tf-g3}.so; do
    [[ -s $path ]] || { echo "Missing runtime asset: $path" >&2; exit 1; }
done
for name in packages engines; do
    [[ -d $assets/$name ]] || { echo "Missing runtime directory: $assets/$name" >&2; exit 1; }
done

# The CUDA operators live beside the experiment modules. Keep writable engines local.
export NV_CODEC_INCLUDE="${NV_CODEC_INCLUDE:-$assets/include}"
bash "$project/scripts/experiments/mfe_4k/preview/build_native.sh"
graph_cuda=${MGMD_GRAPH_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}
"$graph_cuda/bin/nvcc" -std=c++17 -arch=sm_86 -O3 -rdc=true -shared -Xcompiler=-fPIC \
    -L"$graph_cuda/lib" "$project/scripts/experiments/conditional_cuda/graph.cu" -o "$runtime/graph.so"
cp -aL "$assets/project/lib" "$project/lib"
cp -aL "$assets/engines" "$runtime/engines"
install -m 755 "$assets"/{crop,edge,motion,score,sparse}.so "$runtime/"
ln -s "$(realpath "$assets/packages")" "$runtime/packages"
ln -s "$labels" "$runtime/D4_cam3.csv"
ln -s mgmd-linux "$runtime/project"
echo "Ready: $runtime"
