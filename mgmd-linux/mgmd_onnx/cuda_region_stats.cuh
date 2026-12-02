#pragma once

#include <climits>
#include <cuda_runtime.h>

struct Region { int area, first, left, top, right, bottom; };

static __global__ void initialize_regions(Region* regions, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) regions[i] = {0, INT_MAX, INT_MAX, INT_MAX, 0, 0};
}

static __device__ void add_region(Region* target, const Region& part) {
    atomicAdd(&target->area, part.area);
    atomicMin(&target->first, part.first);
    atomicMin(&target->left, part.left);
    atomicMin(&target->top, part.top);
    atomicMax(&target->right, part.right);
    atomicMax(&target->bottom, part.bottom);
}
