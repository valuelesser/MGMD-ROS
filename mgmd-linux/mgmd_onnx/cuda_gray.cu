#include <cuda_runtime.h>

namespace {
__global__ void bgr_to_gray(const unsigned char *bgr, size_t pitch,
                            unsigned char *gray, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const auto *pixel = bgr + size_t(y) * pitch + 3 * x;
    gray[size_t(y) * width + x] =
        (3735 * pixel[0] + 19235 * pixel[1] + 9798 * pixel[2] + 16384) >> 15;
}
}

extern "C" int mgmd_bgr_to_gray(const unsigned char *bgr, size_t pitch,
                               unsigned char *gray, int width, int height,
                               cudaStream_t stream) {
    if (width <= 0 || height <= 0) return cudaErrorInvalidValue;
    const dim3 block(32, 8);
    const dim3 grid((width + 31) / 32, (height + 7) / 8);
    bgr_to_gray<<<grid, block, 0, stream>>>(bgr, pitch, gray, width, height);
    return cudaGetLastError();
}
