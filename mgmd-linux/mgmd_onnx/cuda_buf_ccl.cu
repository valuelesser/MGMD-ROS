// Block-based union-find for binary eight-connected components.
// Each 2x2 tile's foreground pixels are mutually eight-connected.
#include <cuda_runtime.h>
#include "cuda_region_stats.cuh"

__device__ int root(int* parent, int i) {
    for (;;) {
        int next = atomicAdd(parent + i, 0);
        if (next == i) return i;
        i = next;
    }
}

__device__ void join(int* parent, int a, int b) {
    for (;;) {
        a = root(parent, a);
        b = root(parent, b);
        if (a == b) return;
        int hi = max(a, b), lo = min(a, b);
        if (atomicCAS(parent + hi, hi, lo) == hi) return;
    }
}

__global__ void initialize(int* parent, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) parent[i] = i;
}

__global__ void merge(const unsigned char* mask, int w, int h, int tiles_x, int* parent) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h || !mask[y*w+x]) return;
    int tile = (y/2)*tiles_x+x/2;
    for (int dy = -1; dy <= 0; ++dy) {
        for (int dx = -1; dx <= (dy == -1 ? 1 : -1); ++dx) {
            int xx = x+dx, yy = y+dy;
            if (xx < 0 || xx >= w || yy < 0) continue;
            int other = (yy/2)*tiles_x+xx/2;
            if (other != tile && mask[yy*w+xx]) join(parent, tile, other);
        }
    }
}

__global__ void resolve(const unsigned char* mask, int w, int h, int tiles_x,
                        int* parent, int* labels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < w && y < h)
        labels[y*w+x] = mask[y*w+x] ? root(parent, (y/2)*tiles_x+x/2)+1 : 0;
}

extern "C" int mgmd_buf_merge(const unsigned char* mask, int w, int h, int* parent,
                             cudaStream_t stream) {
    int tiles_x = (w+1)/2, tiles = tiles_x*((h+1)/2);
    dim3 block(32, 8), grid((w+31)/32, (h+7)/8);
    initialize<<<(tiles+255)/256, 256, 0, stream>>>(parent, tiles);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    merge<<<grid, block, 0, stream>>>(mask, w, h, tiles_x, parent);
    return cudaGetLastError();
}

extern "C" int mgmd_buf_ccl(const unsigned char* mask, int w, int h, int* parent,
                           int* labels, cudaStream_t stream) {
    auto status = mgmd_buf_merge(mask, w, h, parent, stream);
    if (status != cudaSuccess) return status;
    dim3 block(32, 8), grid((w+31)/32, (h+7)/8);
    resolve<<<grid, block, 0, stream>>>(mask, w, h, (w+1)/2, parent, labels);
    return cudaGetLastError();
}

__global__ void accumulate_tiles(const unsigned char* mask, int w, int h, int tiles_x,
                                 int tiles, const int* parent, Region* regions) {
    int tile = blockIdx.x * blockDim.x + threadIdx.x;
    if (tile >= tiles) return;
    int x0 = 2 * (tile % tiles_x), y0 = 2 * (tile / tiles_x);
    Region part{0, INT_MAX, INT_MAX, INT_MAX, 0, 0};
    #pragma unroll
    for (int dy = 0; dy < 2; ++dy) {
        #pragma unroll
        for (int dx = 0; dx < 2; ++dx) {
            int x = x0 + dx, y = y0 + dy;
            int pixel = y * w + x;
            if (x < w && y < h && mask[pixel]) {
                ++part.area;
                part.first = min(part.first, pixel);
                part.left = min(part.left, x);
                part.top = min(part.top, y);
                part.right = max(part.right, x);
                part.bottom = max(part.bottom, y);
            }
        }
    }
    if (!part.area) return;

    // The merge kernel has finished on this stream, so parents are read-only.
    int label_root = tile;
    for (int next = parent[label_root]; next != label_root; next = parent[label_root])
        label_root = next;
    add_region(regions + (label_root + 1), part);
}

extern "C" int mgmd_buf_region_stats(const unsigned char* mask, int w, int h,
                                    const int* parent, Region* regions, cudaStream_t stream) {
    int tiles_x = (w+1)/2, tiles = tiles_x*((h+1)/2);
    initialize_regions<<<(tiles+256)/256, 256, 0, stream>>>(regions, tiles + 1);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    accumulate_tiles<<<(tiles+255)/256, 256, 0, stream>>>(mask, w, h, tiles_x, tiles,
                                                        parent, regions);
    return cudaGetLastError();
}
