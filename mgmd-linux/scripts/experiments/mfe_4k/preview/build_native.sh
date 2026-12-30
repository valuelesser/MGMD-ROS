#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cuda=${CUDA_HOME:-/usr/local/cuda}
include=${NV_CODEC_INCLUDE:-/usr/local/include}
"${CXX:-g++}" -std=c++17 -O3 -shared -fPIC -I"$cuda/include" -I"$include" \
    encode.cpp -lcuda -ldl -o encode.so
"$cuda/bin/nvcc" -std=c++17 -O3 -shared -Xcompiler=-fPIC -arch=sm_86 -x cu viewer.cpp \
    -lcuda $(pkg-config --cflags --libs libavcodec libavutil) -o viewer.so
