#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cstdint>

namespace {
constexpr int TILE_X = 32;
constexpr int TILE_Y = 8;
constexpr int THREADS = TILE_X * TILE_Y;

__device__ int bound(int i, int size) {
    return max(0, min(i, size - 1));
}

template<bool Dilate, bool Horizontal>
__global__ void binary_pass(const uint8_t *input, uint8_t *output, int w, int h, int radius) {
    const int x = blockIdx.x * TILE_X + threadIdx.x;
    const int y = blockIdx.y * TILE_Y + threadIdx.y;
    if (x >= w || y >= h) return;
    const int first = Horizontal ? max(-radius, -x) : max(-radius, -y);
    const int last = Horizontal ? min(radius, w - 1 - x) : min(radius, h - 1 - y);
    const int stride = Horizontal ? 1 : w;
    int value = !Dilate;
    for (int i = first; i <= last; ++i) {
        const auto pixel = input[y * w + x + i * stride];
        value = Dilate ? value | pixel : value & pixel;
    }
    output[y * w + x] = value;
}

template<bool Dilate>
cudaError_t morphology_pass(const uint8_t *input, uint8_t *scratch, uint8_t *output,
                            int w, int h, int radius, dim3 grid, dim3 block, cudaStream_t stream) {
    binary_pass<Dilate, true><<<grid, block, 0, stream>>>(input, scratch, w, h, radius);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) return error;
    binary_pass<Dilate, false><<<grid, block, 0, stream>>>(scratch, output, w, h, radius);
    return cudaGetLastError();
}

template<bool Dilate, bool Intersect, int StaticRadius>
__global__ void merge_first_pass(const uint8_t *a, const uint8_t *b, uint8_t *output,
                                 int w, int h, int radius_arg) {
    const int radius = StaticRadius ? StaticRadius : radius_arg;
    const int tile_w = TILE_X + 2 * radius;
    const int tile_h = TILE_Y + 2 * radius;
    extern __shared__ uint8_t shared[];
    uint8_t *tile = shared;
    uint8_t *horizontal = tile + tile_w * tile_h;
    const int thread = threadIdx.y * TILE_X + threadIdx.x;
    const int x0 = blockIdx.x * TILE_X;
    const int y0 = blockIdx.y * TILE_Y;
    constexpr uint8_t neutral = !Dilate;

    for (int i = thread; i < tile_w * tile_h; i += THREADS) {
        const int x = x0 + i % tile_w - radius;
        const int y = y0 + i / tile_w - radius;
        uint8_t value = neutral;
        if (x >= 0 && x < w && y >= 0 && y < h) {
            const int pixel = y * w + x;
            value = Intersect ? (a[pixel] & b[pixel]) : (a[pixel] | b[pixel]);
        }
        tile[i] = value;
    }
    __syncthreads();

    for (int i = thread; i < TILE_X * tile_h; i += THREADS) {
        const int offset = (i / TILE_X) * tile_w + i % TILE_X;
        uint8_t value = neutral;
        for (int dx = 0; dx <= 2 * radius; ++dx) {
            value = Dilate ? (value | tile[offset + dx]) : (value & tile[offset + dx]);
        }
        horizontal[i] = value;
    }
    __syncthreads();

    const int x = x0 + threadIdx.x;
    const int y = y0 + threadIdx.y;
    if (x >= w || y >= h) return;
    uint8_t value = neutral;
    for (int dy = 0; dy <= 2 * radius; ++dy) {
        const uint8_t pixel = horizontal[thread + dy * TILE_X];
        value = Dilate ? (value | pixel) : (value & pixel);
    }
    output[y * w + x] = value;
}

template<bool Dilate, bool Intersect>
cudaError_t launch_merge(const uint8_t *a, const uint8_t *b, uint8_t *output, int w, int h,
                         int radius, dim3 grid, dim3 block, cudaStream_t stream) {
    const size_t bytes = (2 * TILE_X + 2 * radius) * (TILE_Y + 2 * radius);
    if (radius == 1) {
        merge_first_pass<Dilate, Intersect, 1><<<grid, block, bytes, stream>>>(
            a, b, output, w, h, radius);
    } else {
        merge_first_pass<Dilate, Intersect, 0><<<grid, block, bytes, stream>>>(
            a, b, output, w, h, radius);
    }
    return cudaGetLastError();
}

template<bool Intersect>
cudaError_t merged_morphology(const uint8_t *a, const uint8_t *b, uint8_t *scratch,
                              uint8_t *temp, uint8_t *output, int w, int h,
                              int opening, int closing, dim3 grid, dim3 block,
                              cudaStream_t stream) {
    if (opening) {
        auto error = launch_merge<false, Intersect>(
            a, b, temp, w, h, opening, grid, block, stream);
        if (error != cudaSuccess) return error;
        error = morphology_pass<true>(temp, scratch, closing ? temp : output,
                                       w, h, opening + closing, grid, block, stream);
        if (error != cudaSuccess || !closing) return error;
    } else {
        auto error = launch_merge<true, Intersect>(
            a, b, temp, w, h, closing, grid, block, stream);
        if (error != cudaSuccess) return error;
    }
    return morphology_pass<false>(temp, scratch, output, w, h, closing, grid, block, stream);
}

__device__ float sample(const uint8_t *input, int x, int y, int w, int h, size_t pitch) {
    return x >= 0 && x < w && y >= 0 && y < h ? input[size_t(y) * pitch + x] : 0;
}

__device__ uint8_t remap(const uint8_t *input, float x, float y, int w, int h, size_t pitch) {
    if (!(x > -1 && x < w && y > -1 && y < h)) return 0;
    const int x1 = __float2int_rd(x), y1 = __float2int_rd(y);
    const int x2 = x1 + 1, y2 = y1 + 1;
    // Match the accumulation and round-to-nearest of OpenCV CUDA LinearFilter.
    float out = sample(input, x1, y1, w, h, pitch) * ((x2 - x) * (y2 - y));
    out = fmaf(sample(input, x2, y1, w, h, pitch), (x - x1) * (y2 - y), out);
    out = fmaf(sample(input, x1, y2, w, h, pitch), (x2 - x) * (y - y1), out);
    out = fmaf(sample(input, x2, y2, w, h, pitch), (x - x1) * (y - y1), out);
    return min(255, max(0, __float2int_rn(out)));
}

__global__ void warp_diff(const uint8_t *source, size_t source_pitch, const uint8_t *center,
                          size_t center_pitch, const float *m, uint16_t *delta, int *partial,
                          int w, int h) {
    using Reduce = cub::BlockReduce<int, TILE_X, cub::BLOCK_REDUCE_WARP_REDUCTIONS, TILE_Y>;
    __shared__ Reduce::TempStorage temp;
    const int x = blockIdx.x * TILE_X + threadIdx.x;
    const int y = blockIdx.y * TILE_Y + threadIdx.y;
    int diff = 0;
    if (x < w && y < h) {
        // Compile with --fmad=false to match the separate Torch coordinate operations.
        const float z = m[6] * x + m[7] * y + m[8];
        const float factor = z == 0 ? 0 : __fdiv_rn(1.0f, z);
        const float sx = (m[0] * x + m[1] * y + m[2]) * factor;
        const float sy = (m[3] * x + m[4] * y + m[5]) * factor;
        const bool valid = sx >= 0 && sx <= w - 1 && sy >= 0 && sy <= h - 1;
        diff = abs(int(center[size_t(y) * center_pitch + x]) -
                   int(remap(source, sx, sy, w, h, source_pitch)));
        // Border samples contribute to the global mean even where the mask is invalid.
        delta[y * w + x] = (valid ? 256 : 0) | diff;
    }
    if (partial) {
        int sum = Reduce(temp).Sum(diff);
        if (threadIdx.x == 0 && threadIdx.y == 0)
            partial[blockIdx.y * gridDim.x + blockIdx.x] = sum;
    }
}

template<int Radius>
__global__ void threshold_mask(const uint16_t *delta, const int64_t *sum, uint8_t *mask,
                               int threshold, int w, int h) {
    constexpr int SH_X = TILE_X + 2 * Radius, SH_Y = TILE_Y + 2 * Radius;
    __shared__ uint8_t tile[SH_Y][SH_X];
    __shared__ int cutoff;
    const int thread = threadIdx.y * TILE_X + threadIdx.x;
    if (thread == 0) cutoff = threshold + (sum ? *sum / (int64_t(w) * h) : 0);
    __syncthreads();
    for (int i = thread; i < SH_X * SH_Y; i += THREADS) {
        const int gx = bound(int(blockIdx.x) * TILE_X + i % SH_X - Radius, w);
        const int gy = bound(int(blockIdx.y) * TILE_Y + i / SH_X - Radius, h);
        const auto value = delta[gy * w + gx];
        tile[i / SH_X][i % SH_X] = (value & 256) && (value & 255) > cutoff;
    }
    __syncthreads();
    const int x = blockIdx.x * TILE_X + threadIdx.x;
    const int y = blockIdx.y * TILE_Y + threadIdx.y;
    if (x >= w || y >= h) return;
    int count = 0;
    for (int dy = 0; dy < 2 * Radius + 1; ++dy)
        for (int dx = 0; dx < 2 * Radius + 1; ++dx)
            count += tile[threadIdx.y + dy][threadIdx.x + dx];
    constexpr int side = 2 * Radius + 1;
    mask[y * w + x] = (delta[y * w + x] & 256) && count > side * side / 2;
}

dim3 grid_size(int w, int h) {
    return dim3((w + TILE_X - 1) / TILE_X, (h + TILE_Y - 1) / TILE_Y);
}
}

extern "C" int mgmd_binary_morphology(const uint8_t *input, uint8_t *scratch, uint8_t *temp,
                                     uint8_t *output, int w, int h, int opening, int closing,
                                     cudaStream_t stream) {
    const dim3 block(TILE_X, TILE_Y);
    const dim3 grid = grid_size(w, h);
    // Adjacent dilations have additive radii for a rectangular neighborhood.
    if (opening) {
        auto error = morphology_pass<false>(input, scratch, temp, w, h, opening, grid, block, stream);
        if (error != cudaSuccess) return error;
        input = temp;
    }
    auto error = morphology_pass<true>(input, scratch, closing ? temp : output, w, h,
                                       opening + closing, grid, block, stream);
    if (error != cudaSuccess || !closing) return error;
    return morphology_pass<false>(temp, scratch, output, w, h, closing, grid, block, stream);
}

extern "C" int mgmd_merge_binary_morphology(const uint8_t *a, const uint8_t *b,
                                           uint8_t *scratch, uint8_t *temp, uint8_t *output,
                                           int w, int h, int opening, int closing, int intersect,
                                           cudaStream_t stream) {
    const dim3 block(TILE_X, TILE_Y);
    const dim3 grid = grid_size(w, h);
    if (intersect)
        return merged_morphology<true>(a, b, scratch, temp, output, w, h, opening, closing,
                                      grid, block, stream);
    return merged_morphology<false>(a, b, scratch, temp, output, w, h, opening, closing,
                                   grid, block, stream);
}

extern "C" int mgmd_warp_diff(const uint8_t *source, size_t source_pitch, const uint8_t *center,
                              size_t center_pitch, const float *matrix, uint16_t *delta,
                              int *partial, int w, int h, cudaStream_t stream) {
    warp_diff<<<grid_size(w, h), dim3(TILE_X, TILE_Y), 0, stream>>>(
        source, source_pitch, center, center_pitch, matrix, delta, partial, w, h);
    return cudaGetLastError();
}

extern "C" int mgmd_threshold_mask(const uint16_t *delta, const int64_t *sum, uint8_t *mask,
                                   int threshold, int median, int w, int h, cudaStream_t stream) {
    const dim3 block(TILE_X, TILE_Y);
    const dim3 grid = grid_size(w, h);
    if (median == 5)
        threshold_mask<2><<<grid, block, 0, stream>>>(delta, sum, mask, threshold, w, h);
    else
        threshold_mask<0><<<grid, block, 0, stream>>>(delta, sum, mask, threshold, w, h);
    return cudaGetLastError();
}
