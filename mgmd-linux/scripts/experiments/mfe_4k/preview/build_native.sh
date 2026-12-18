#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cuda=${CUDA_HOME:-/usr/local/cuda}
include=${NV_CODEC_INCLUDE:-/usr/local/include}
"${CXX:-g++}" -std=c++17 -O3 -shared -fPIC -I"$cuda/include" -I"$include" \
    encode.cpp -lcuda -ldl -o encode.so
"${CXX:-g++}" -std=c++17 -O3 -shared -fPIC viewer.cpp \
    $(pkg-config --cflags --libs libavcodec libswscale libavutil) -o viewer.so
