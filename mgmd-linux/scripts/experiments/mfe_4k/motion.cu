#include <cuda_runtime.h>
#include <cstdint>

// One warp writes one word. Unused high bits always leave a pass as zero.
__global__ void pack_mask(const uint8_t* src, unsigned* dst, int w, int h) {
    int x = blockIdx.x*32 + threadIdx.x, y = blockIdx.y*8 + threadIdx.y;
    if (y >= h) return;
    unsigned bits = __ballot_sync(~0u, x < w && src[y*w+x]);
    if (!threadIdx.x) dst[y*gridDim.x + blockIdx.x] = bits;
}

extern "C" int pack_bytes(const uint8_t* src, unsigned* dst, int w, int h, cudaStream_t s) {
    pack_mask<<<dim3((w+31)/32,(h+7)/8),dim3(32,8),0,s>>>(src,dst,w,h);
    return cudaGetLastError();
}

template<bool Dilate>
__device__ unsigned read_word(const unsigned* src, int col, int y, int w, int h) {
    int stride = (w+31)/32;
    if (unsigned(col) >= unsigned(stride) || unsigned(y) >= unsigned(h))
        return Dilate ? 0u : ~0u;
    unsigned v = src[y*stride+col];
    if (!Dilate && col == stride-1 && (w&31)) v |= ~0u << (w&31);
    return v;
}

template<bool Dilate, int R, bool Horizontal>
__global__ void morph(const unsigned* src, unsigned* dst, int w, int h) {
    int col = blockIdx.x*32 + threadIdx.x, y = blockIdx.y*8 + threadIdx.y;
    int stride = (w+31)/32;
    if (col >= stride || y >= h) return;
    unsigned x = read_word<Dilate>(src,col,y,w,h), out = x;
    unsigned left = 0, right = 0;
    if (Horizontal) {
        left = read_word<Dilate>(src,col-1,y,w,h);
        right = read_word<Dilate>(src,col+1,y,w,h);
    }
    #pragma unroll
    for (int i=1; i<=R; ++i) {
        unsigned a = Horizontal ? __funnelshift_l(left,x,i) : read_word<Dilate>(src,col,y-i,w,h);
        unsigned b = Horizontal ? __funnelshift_r(x,right,i) : read_word<Dilate>(src,col,y+i,w,h);
        out = Dilate ? (out | a | b) : (out & a & b);
    }
    if (col == stride-1 && (w&31)) out &= (1u << (w&31))-1;
    dst[y*stride+col] = out;
}

template<bool Dilate, int R>
void pass(unsigned* data, unsigned* scratch, int w, int h, cudaStream_t s) {
    dim3 grid((w+1023)/1024,(h+7)/8), block(32,8);
    morph<Dilate,R,true><<<grid,block,0,s>>>(data,scratch,w,h);
    morph<Dilate,R,false><<<grid,block,0,s>>>(scratch,data,w,h);
}

extern "C" int packed_morph(unsigned* data, unsigned* scratch, int w, int h, cudaStream_t s) {
    pass<false,1>(data,scratch,w,h,s);
    pass<true,4>(data,scratch,w,h,s);
    pass<false,3>(data,scratch,w,h,s);
    return cudaGetLastError();
}

// Two independent thresholds and validity flags. Sum the low and high byte
// independently (both sums <=25), then OR the two median decisions.
__global__ void dual(const uint16_t* a, const uint16_t* b, const int64_t* sa, const int64_t* sb,
                     unsigned* out, int base, int w, int h) {
    __shared__ int tile[12][36], ta, tb;
    int t = threadIdx.y*32 + threadIdx.x;
    if (!t) {
        ta = base + *sa / (int64_t(w)*h);
        tb = base + *sb / (int64_t(w)*h);
    }
    __syncthreads();
    int x0 = blockIdx.x*32, y0 = blockIdx.y*8;
    for (int j=t; j<432; j+=256) {
        int x = min(w-1,max(0,x0+j%36-2)), y = min(h-1,max(0,y0+j/36-2));
        int va = a[y*w+x], vb = b[y*w+x];
        tile[j/36][j%36] = ((va&256) && (va&255)>ta) | (((vb&256) && (vb&255)>tb)<<8);
    }
    __syncthreads();
    int x = x0+threadIdx.x, y = y0+threadIdx.y;
    if (y >= h) return;
    int sum = 0;
    #pragma unroll
    for (int i=0; i<5; ++i)
        #pragma unroll
        for (int j=0; j<5; ++j)
            sum += tile[threadIdx.y+i][threadIdx.x+j];
    bool keep = x < w && (((a[y*w+x]&256) && (sum&255)>=13) ||
                          ((b[y*w+x]&256) && (sum>>8)>=13));
    unsigned bits = __ballot_sync(~0u,keep);
    if (!threadIdx.x) out[y*gridDim.x + blockIdx.x] = bits;
}

extern "C" int dual_mask(const uint16_t* a, const uint16_t* b, const int64_t* sa, const int64_t* sb,
                         unsigned* out, int base, int w, int h, cudaStream_t s) {
    dual<<<dim3((w+31)/32,(h+7)/8),dim3(32,8),0,s>>>(a,b,sa,sb,out,base,w,h);
    return cudaGetLastError();
}
