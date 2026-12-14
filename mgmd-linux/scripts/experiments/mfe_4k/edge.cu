// Experimental 8-connected BUF. Reuse the original join, init and label resolver.
#include "cuda_buf_ccl.cu"

template<bool Packed>
__device__ bool pixel(const unsigned char* m, int w, int h, int x, int y) {
    if (unsigned(x) >= unsigned(w) || unsigned(y) >= unsigned(h)) return false;
    if (Packed) return (reinterpret_cast<const unsigned*>(m)[y*((w+31)/32)+x/32] >> (x&31)) & 1;
    return m[y*w+x];
}

// Compact each warp with one reservation. All 32 lanes participate, even on borders.
__device__ void append(bool take, int value, int* list, int* count) {
    unsigned bits = __ballot_sync(~0u, take);
    if (!bits) return;
    int lane = threadIdx.x & 31;
    int start = lane == 0 ? atomicAdd(count, __popc(bits)) : 0;
    start = __shfl_sync(~0u, start, 0);
    if (take) list[start + __popc(bits & ((1u << lane)-1))] = value;
}

template<bool Packed>
__global__ void edges(const unsigned char* m, int w, int h, int* parent, int* active, int* counts) {
    int tx = blockIdx.x*32 + threadIdx.x, ty = blockIdx.y*8 + threadIdx.y;
    int x = 2*tx, y = 2*ty, stride = (w+1)/2, i = ty*stride+tx;
    bool a = pixel<Packed>(m,w,h,x,y), b = pixel<Packed>(m,w,h,x+1,y);
    bool c = pixel<Packed>(m,w,h,x,y+1);
    if (active) {
        int bits = a | (b<<1) | (c<<2) | (pixel<Packed>(m,w,h,x+1,y+1)<<3);
        append(bits != 0, (i<<4)|bits, active, counts);
    }
    if ((a || b) && (pixel<Packed>(m,w,h,x,y-1) || pixel<Packed>(m,w,h,x+1,y-1)))
        join(parent,i,i-stride);
    if ((a || c) && (pixel<Packed>(m,w,h,x-1,y) || pixel<Packed>(m,w,h,x-1,y+1)))
        join(parent,i,i-1);
    if (a && pixel<Packed>(m,w,h,x-1,y-1)) join(parent,i,i-stride-1);
    if (b && pixel<Packed>(m,w,h,x+2,y-1)) join(parent,i,i-stride+1);
}

extern "C" int unique_merge(const unsigned char* m, int w, int h, int* parent, int* active,
                            int* counts, int packed, cudaStream_t s) {
    int n = ((w+1)/2)*((h+1)/2);
    initialize<<<(n+255)/256,256,0,s>>>(parent,n);
    dim3 grid((w+63)/64,(h+15)/16), block(32,8);
    if (packed) edges<true><<<grid,block,0,s>>>(m,w,h,parent,active,counts);
    else edges<false><<<grid,block,0,s>>>(m,w,h,parent,active,counts);
    return cudaGetLastError();
}

__global__ void prepare(const int* parent, const int* active, int* roots, int* counts, Region* r) {
    int j = blockIdx.x*256 + threadIdx.x;
    int i = j < counts[0] ? active[j] >> 4 : -1;
    bool keep = i >= 0 && parent[i] == i;
    if (keep) r[i+1] = {0, INT_MAX, INT_MAX, INT_MAX, 0, 0};
    if (!j) r[0] = {0, INT_MAX, INT_MAX, INT_MAX, 0, 0};
    append(keep, i+1, roots, counts+1);
}

__global__ void reduce_active(int w, const int* parent, const int* active, const int* counts,
                              Region* r) {
    int j = blockIdx.x*256 + threadIdx.x;
    if (j >= counts[0]) return;
    int i = active[j] >> 4, bits = active[j] & 15, stride = (w+1)/2;
    int x = (i%stride)*2, y = (i/stride)*2, k = __ffs(bits)-1;
    int first = (y+k/2)*w+x+(k&1);
    while (parent[i] != i) i = parent[i];
    add_region(r+i+1, {__popc(bits), first, x+!(bits&5), y+!(bits&3),
                       x+!!(bits&10), y+!!(bits&12)});
}

__global__ void select_active(const Region* r, const int* roots, int* counts, int lo, int hi,
                              int aspect, float amin, float amax, int shift, long long* keys) {
    int j = blockIdx.x*256 + threadIdx.x;
    if (j >= counts[1]) return;
    int i = roots[j];
    Region a = r[i];
    if (a.area < lo || (hi && a.area > hi)) return;
    int w = a.right-a.left+1, h = a.bottom-a.top+1;
    if (aspect && (w < amin*h || w > amax*h)) return;
    keys[atomicAdd(counts+2,1)] = (static_cast<long long>(a.first)<<shift) | i;
}

extern "C" int sparse_stats(int w, int n, const int* parent, const int* active, int* roots,
                            int* counts, Region* r, int lo, int hi, int aspect, float amin,
                            float amax, int shift, long long* keys, cudaStream_t s) {
    int grid = (n+255)/256;
    prepare<<<grid,256,0,s>>>(parent,active,roots,counts,r);
    reduce_active<<<grid,256,0,s>>>(w,parent,active,counts,r);
    select_active<<<grid,256,0,s>>>(r,roots,counts,lo,hi,aspect,amin,amax,shift,keys);
    return cudaGetLastError();
}
