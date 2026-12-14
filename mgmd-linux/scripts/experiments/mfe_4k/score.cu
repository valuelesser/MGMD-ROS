#include <cuda_runtime.h>
#include <cmath>

// FP64, one hypothesis per block. Failed solves score zero, including for
// the winner in the all-zero tie. Keep the first maximum as in torch.argmax.
__device__ bool inlier(const double* p, const double2& uv, const double2& xy, double cut) {
    double d = 1. + (p[6]*xy.x + p[7]*xy.y);
    double dx = (xy.x*p[0] + xy.y*p[1] + p[2])/d - uv.x;
    double dy = (xy.x*p[3] + xy.y*p[4] + p[5])/d - uv.y;
    return dx*dx + dy*dy <= cut;
}

__global__ void evaluate(const double* p, const int* info, const double2* src, const double2* dst,
                         const bool* valid, int n, double cut, int* scores) {
    int i = blockIdx.x, t = threadIdx.x;
    __shared__ int partial[8];
    int count = 0;
    if (!info[i])
        for (int j=t; j<n; j+=256)
            count += valid[j] && inlier(p+i*8,src[j],dst[j],cut);
    for (int k=16; k; k>>=1) count += __shfl_down_sync(~0u,count,k);
    if (!(t&31)) partial[t/32] = count;
    __syncthreads();
    if (!t) {
        int total = 0;
        for (int k=0; k<8; ++k) total += partial[k];
        scores[i] = total;
    }
}

__global__ void winner(const double* p, const int* info, const double2* src, const double2* dst,
                       const bool* valid, int n, double cut, const int* scores, int m, bool* keep) {
    __shared__ int best;
    if (!threadIdx.x) {
        int top = 0;
        for (int i=1; i<m; ++i) if (scores[i] > scores[top]) top = i;
        best = top;
    }
    __syncthreads();
    for (int j=threadIdx.x; j<n; j+=256)
        keep[j] = valid[j] && !info[best] && inlier(p+best*8,src[j],dst[j],cut);
}

extern "C" int score(const double* p, const int* info, const double2* src, const double2* dst,
                     const bool* valid, int n, double cut, int* scores, int m, bool* keep,
                     cudaStream_t s) {
    evaluate<<<m,256,0,s>>>(p,info,src,dst,valid,n,cut,scores);
    winner<<<1,256,0,s>>>(p,info,src,dst,valid,n,cut,scores,m,keep);
    return cudaGetLastError();
}

// Separate, experimental FP64 partial pivoting. Each lane owns a row.
// A pivot swaps row contents, never the equation indices.
__global__ void solve8(const double* a, const double* b, double* out, int* info) {
    int i = blockIdx.x, t = threadIdx.x;
    double row[9];
    #pragma unroll
    for (int j=0; j<8; ++j) row[j] = a[i*64+t*8+j];
    row[8] = b[i*8+t];
    int status = 0;
    constexpr unsigned lanes = 255;
    #pragma unroll
    for (int k=0; k<8; ++k) {
        double v = fabs(row[k]), largest = -1;
        int pivot = k;
        #pragma unroll
        for (int j=k; j<8; ++j) {
            double candidate = __shfl_sync(lanes,v,j);
            if (candidate > largest) { largest = candidate; pivot = j; }
        }
        if (largest <= 0) { status = k+1; break; }
        int from = t == pivot ? k : t == k ? pivot : t;
        #pragma unroll
        for (int j=k; j<=8; ++j) row[j] = __shfl_sync(lanes,row[j],from);
        double div = __shfl_sync(lanes,row[k],k);
        double factor = row[k];
        #pragma unroll
        for (int j=k+1; j<=8; ++j) {
            double q = __shfl_sync(lanes,row[j],k)/div;
            row[j] = t == k ? q : row[j]-factor*q;
        }
    }
    out[i*8+t] = row[8];
    if (!t) info[i] = status;
}

extern "C" int solve(const double* a, const double* b, double* out, int* info, int m, cudaStream_t s) {
    solve8<<<m,8,0,s>>>(a,b,out,info);
    return cudaGetLastError();
}
