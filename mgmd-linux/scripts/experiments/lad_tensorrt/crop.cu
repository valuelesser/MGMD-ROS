#include <cuda_runtime.h>

// Reproduce the normalized float grid and its conversion back to image coordinates.
__device__ float position(float lo, float hi, int index, int extent) {
    const float fraction = (index + .5f) * (1.f / 32);
    const float sample = fmaxf(lo, fminf(lo + fraction * fmaxf(1.f, hi - lo) - .5f, hi - 1.f));
    const float grid = (2.f * sample + 1.f) * (1.f / extent) - 1.f;
    return fminf(extent - 1.f, fmaxf(0.f, ((grid + 1.f) * extent - 1.f) * .5f));
}

template<typename Box>
__global__ void lac_crop(const unsigned char* image, int width, int height, size_t row_stride,
                         const Box* boxes, int box_stride, float* output,
                         const int* active = nullptr) {
    constexpr int side = 32, area = side * side;
    const int id = blockIdx.x;
    if (active && id >= *active) return;
    const Box* box = boxes + id * box_stride;
    const float left = fmaxf(0.f, trunc(box[0]) - 2);
    const float top = fmaxf(0.f, trunc(box[1]) - 2);
    const float right = fminf(width, nearbyint(box[2]) + 2);
    const float bottom = fminf(height, nearbyint(box[3]) + 2);
    for (int i = threadIdx.x; i < area; i += blockDim.x) {
        const float x = position(left, right, i % side, width);
        const float y = position(top, bottom, i / side, height);
        const int x0 = __float2int_rd(x), y0 = __float2int_rd(y);
        const int x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1);
        const float wx0 = x0 + 1.f - x, wx1 = x - x0;
        const float wy0 = y0 + 1.f - y, wy1 = y - y0;
        const float w00 = wx0 * wy0, w01 = wx1 * wy0, w10 = wx0 * wy1, w11 = wx1 * wy1;
        const unsigned char* row0 = image + row_stride * y0;
        const unsigned char* row1 = image + row_stride * y1;
        #pragma unroll
        for (int channel = 0; channel < 3; ++channel) {
            const int bgr = 2 - channel;
            // Grid sampler accumulates each of the four taps in order.
            float value = w00 * row0[3 * x0 + bgr];
            value = fmaf(w01, row0[3 * x1 + bgr], value);
            value = fmaf(w10, row1[3 * x0 + bgr], value);
            value = fmaf(w11, row1[3 * x1 + bgr], value);
            output[(id * 3 + channel) * area + i] = nearbyintf(value) * (1.f / 255);
        }
    }
}

extern "C" int crop(const unsigned char* image, int width, int height, size_t row_stride,
                    const void* boxes, int count, int box_stride, bool use_double,
                    float* output, cudaStream_t stream) {
    if (use_double)
        lac_crop<<<count, 128, 0, stream>>>(image, width, height, row_stride,
                                           static_cast<const double*>(boxes), box_stride, output);
    else
        lac_crop<<<count, 128, 0, stream>>>(image, width, height, row_stride,
                                           static_cast<const float*>(boxes), box_stride, output);
    return cudaGetLastError();
}
