// Experimental single-class LAD postprocessing and BUF region measurements.
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
#include <math_constants.h>
#include "cuda_region_stats.cuh"

extern "C" int mgmd_host_pointer(void **device, void *host) {
    return cudaHostGetDevicePointer(device, host, 0);
}

__global__ void accumulate(const int *labels, int pixels, int width, Region *regions) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixels || labels[i] == 0) return;
    Region *r = regions + labels[i];
    int x = i % width, y = i / width;
    add_region(r, {1, i, x, y, x, y});
}

extern "C" int mgmd_regions(const int *labels, int width, int height, Region *regions,
                            int capacity, cudaStream_t stream) {
    initialize_regions<<<(capacity+255)/256,256,0,stream>>>(regions, capacity);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    accumulate<<<(width*height+255)/256,256,0,stream>>>(labels, width*height, width, regions);
    return cudaGetLastError();
}

constexpr int region_threads = 256;

__global__ void collect_regions(const Region* regions, int slots, int min_area, int max_area,
                                bool aspect_filter, float min_aspect, float max_aspect,
                                int slot_bits, long long* keys, int* count) {
    using Scan = cub::BlockScan<int, region_threads>;
    __shared__ Scan::TempStorage scan;
    __shared__ int block_start;

    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    int area = slot < slots ? regions[slot].area : 0;
    bool keep = area >= min_area && (!max_area || area <= max_area);
    if (keep && aspect_filter) {
        const Region& region = regions[slot];
        int width = region.right - region.left + 1;
        int height = region.bottom - region.top + 1;
        keep = width >= min_aspect * height && width <= max_aspect * height;
    }
    if (!__syncthreads_or(keep)) return;

    int index, block_count;
    Scan(scan).ExclusiveSum(static_cast<int>(keep), index, block_count);
    if (threadIdx.x == 0) block_start = atomicAdd(count, block_count);
    __syncthreads();
    if (keep) {
        long long first = regions[slot].first;
        keys[block_start + index] = (first << slot_bits) | slot;
    }
}

extern "C" int mgmd_collect_regions(const Region* regions, int slots, int min_area, int max_area,
                                    int aspect_filter, float min_aspect, float max_aspect,
                                    int slot_bits, long long* keys, int* count,
                                    cudaStream_t stream) {
    collect_regions<<<(slots + region_threads - 1) / region_threads, region_threads, 0, stream>>>(
        regions, slots, min_area, max_area, aspect_filter != 0, min_aspect, max_aspect,
        slot_bits, keys, count);
    return cudaGetLastError();
}

// Keep the same greedy, score-ordered top 300 as YOLOv5, then choose the
// rounded, clipped box nearest the crop centre. One kernel handles one ROI.
__global__ void select_box(const float *raw, const long long *order, int n,
                           float threshold, float *out) {
    float4 kept[300];
    int count = 0;
    float best = CUDART_INF_F;
    for (int k = 0; k < n && count < 300; ++k) {
        const float *p = raw + 6*order[k];
        float score = p[4]*p[5];
        if (score <= threshold) break;
        if (!(p[4] > threshold && score > threshold)) continue;
        float4 box = make_float4(p[0]-p[2]/2, p[1]-p[3]/2, p[0]+p[2]/2, p[1]+p[3]/2);
        bool suppressed = false;
        for (int j = 0; j < count; ++j) {
            float4 b = kept[j];
            float inter = fmaxf(0, fminf(b.z,box.z)-fmaxf(b.x,box.x)) *
                          fmaxf(0, fminf(b.w,box.w)-fmaxf(b.y,box.y));
            float area = (box.z-box.x)*(box.w-box.y) + (b.z-b.x)*(b.w-b.y);
            if (inter / (area-inter) > .45f) { suppressed = true; break; }
        }
        if (suppressed) continue;
        kept[count++] = box;
        float coords[] = {box.x, box.y, box.z, box.w};
        for (int j=0; j<4; ++j) coords[j] = fminf(320, fmaxf(0, nearbyintf(coords[j])));
        float x = (coords[0]+coords[2])*.5f-160, y = (coords[1]+coords[3])*.5f-160;
        float distance = x*x+y*y;
        if (distance < best) {
            best = distance;
            for (int j=0; j<4; ++j) out[j] = coords[j];
            out[4] = score;
        }
    }
}

extern "C" int mgmd_select_box(const float *raw, const long long *order, int n,
                               float threshold, float *out, cudaStream_t stream) {
    select_box<<<1,1,0,stream>>>(raw, order, n, threshold, out);
    return cudaGetLastError();
}
