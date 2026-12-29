// Mixed precision engine for the two pinned MGMD exports. All launches share
// one stream. Only the kernels inspect actual track and detection counts.
#include "../lad_tensorrt/crop.cu"
#include <mma.h>

struct Input {
    const double *boxes;
    const long long *ids;
    const int *n, *status;
    const double *prev;
    const long long *seq;
    int capacity, slots;
};
struct Batch {
    int *counts; // fresh, remaining LAD, reused, error, offset, total LAD
    double *fresh, *reuse; // xyxy, confidence, id, streak
    float *crops, *logits;
    int *indices;
    int *origins;
    float *images;
};

__global__ void route(Input in, Batch b) {
    int *c = b.counts;
    for (int k=0; k<6; ++k) c[k]=0;
    if (*in.status || *in.n < 0 || *in.n > in.capacity) {
        c[3] = *in.status ? *in.status : 3;
        return;
    }
    // Single ordered pass for the reference implementation. The snapshot
    // contains only rows emitted by the previous processed window.
    for (int i=0; i<*in.n; ++i) {
        const double *old = nullptr;
        for (int j=0; j<in.prev[1]; ++j) {
            const double *p = in.prev + 7*(j+1);
            if (p[5] == in.ids[i]) { old = p; break; }
        }
        bool reuse = old && old[6] >= 3;
        double *row = reuse ? b.reuse + 7*c[2]++ : b.fresh + 7*c[0]++;
        for (int k=0; k<4; ++k) row[k] = in.boxes[4*i+k];
        row[4] = reuse ? old[4] : 0;
        row[5] = in.ids[i];
        row[6] = reuse ? 3 : (old && in.prev[0]+1 == *in.seq ? old[6]+1 : 1);
    }
}

template<int C, int O, int H>
__device__ void pool_conv(const float *x, const float *w, float *y) {
    constexpr int W=(H-4)/2, K=C*25;
    for (int i=threadIdx.x; i<O*W*W; i+=blockDim.x) {
        int oc=i/(W*W), r=(i/W)%W, col=i%W;
        float best=0;
        for (int q=0; q<4; ++q) {
            float v=w[O*K+oc];
            int start=(r*2+q/2)*H+col*2+q%2;
            for (int k=0; k<K; ++k)
                v=fmaf(w[oc*K+k], x[start+(k/25)*H*H+(k/5%5)*H+k%5], v);
            best=fmaxf(v,best);
        }
        y[i]=best;
    }
    __syncthreads();
}

template<int C, int O>
__device__ void linear(const float *x, const float *w, float *y) {
    int i=threadIdx.x;
    if (i<O) {
        float v=w[C*O+i];
        for (int j=0; j<C; ++j) v=fmaf(x[j],w[i*C+j],v);
        y[i]=O==2 ? v : fmaxf(0,v);
    }
    __syncthreads();
}

__global__ void lac(Batch b, const float *w) {
    int i=blockIdx.x;
    if (i>=b.counts[0]) return;
    __shared__ float a[6*14*14], d[400];
    pool_conv<3,6,32>(b.crops+i*3072,w,a);
    w+=6*76;
    pool_conv<6,16,14>(a,w,d);
    w+=16*151;
    linear<400,120>(d,w,a);
    w+=120*401;
    linear<120,84>(a,w,d);
    w+=84*121;
    linear<84,2>(d,w,b.logits+2*i);
}

__global__ void compact(Batch b, int width, int height) {
    int n=0;
    for (int i=0; i<b.counts[0]; ++i) {
        // P(class=1) >= 0.5 for two finite logits.
        if (!(b.logits[2*i+1] >= b.logits[2*i])) continue;
        b.indices[n]=i;
        const double *box=b.fresh+7*i;
        for (int k=0; k<2; ++k) {
            int p=__double2int_rn((box[k]+box[k+2])*0.5-160);
            b.origins[2*n+k]=max(0,min(p,(k?height:width)-320));
        }
        ++n;
    }
    b.counts[1]=b.counts[5]=n;
}

__global__ void lad_crop(Batch b, const unsigned char *frame, size_t pitch) {
    int id=blockIdx.y;
    if (id>=b.counts[1] || b.counts[3]) return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int row=id+b.counts[4];
    int x=b.origins[2*row]+i%320, y=b.origins[2*row+1]+i/320;
    for (int k=0; k<3; ++k)
        b.images[(id*3+k)*102400+i]=frame[y*pitch+3*x+2-k]/255.f;
}

extern "C" int prepare(Input in, Batch b, const unsigned char *frame, int width,
                       int height, size_t pitch, const float *w, cudaStream_t s) {
    route<<<1,1,0,s>>>(in,b);
    lac_crop<<<in.capacity,128,0,s>>>(frame,width,height,pitch,b.fresh,7,b.crops,b.counts);
    lac<<<in.capacity,256,0,s>>>(b,w);
    compact<<<1,1,0,s>>>(b,width,height);
    return cudaGetLastError();
}

// A 16x16 block computes a 64x64 tile, reusing each activation and weight
// across four accumulators in each direction. Keep the original K order.
template<int K, int S, int P>
__global__ void conv(const int *counts, const float *x, const float *w,
                     float *y, int c, int h, int o, int side, int activate) {
    int id=blockIdx.z;
    if (id>=counts[1] || counts[3]) return;
    int tx=threadIdx.x, ty=threadIdx.y;
    int tid=ty*16+tx, n0=blockIdx.x*64, m0=blockIdx.y*64;
    int depth=c*K*K, area=side*side;
    x+=id*c*h*h;
    __shared__ float a[8][64], b[8][64];
    float sum[4][4]={};
    const int pos=n0+tid%64;
    const int top=(pos/side)*S-P, left=(pos%side)*S-P;
    for (int base=0; base<depth; base+=8) {
        #pragma unroll
        for (int u=0; u<512; u+=256) {
            int i=tid+u, k=base+i/64, oc=m0+i/8;
            int r=top+k/K%K, col=left+k%K;
            bool valid=k<depth && pos<area && (unsigned)r<h && (unsigned)col<h;
            if (K==1) b[i/64][i%64]=pos<area && k<depth ? x[k*area+pos] : 0;
            else b[i/64][i%64]=valid ? x[(k/(K*K)*h+r)*h+col] : 0;
            a[i%8][i/8]=oc<o && base+i%8<depth ? w[oc*depth+base+i%8] : 0;
        }
        __syncthreads();
        #pragma unroll
        for (int t=0; t<8; ++t) {
            #pragma unroll
            for (int m=0; m<4; ++m) {
                #pragma unroll
                for (int n=0; n<4; ++n)
                    sum[m][n]=fmaf(a[t][ty+m*16],b[t][tx+n*16],sum[m][n]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int m=0; m<4; ++m) {
        int oc=m0+ty+m*16;
        if (oc>=o) continue;
        #pragma unroll
        for (int n=0; n<4; ++n) {
            int j=n0+tx+n*16;
            if (j>=area) continue;
            float v=sum[m][n]+w[depth*o+oc];
            y[(id*o+oc)*area+j]=activate ? v/(1.f+expf(-v)) : v;
        }
    }
}

extern "C" int convolution(const int *counts, const float *x, const float *w, float *y,
                           int slots, int c, int h, int o, int side, int k, int stride,
                           int act, cudaStream_t s) {
    dim3 grid((side*side+63)/64,(o+63)/64,slots), block(16,16);
    #define LAUNCH(K,S,P) conv<K,S,P><<<grid,block,0,s>>>(counts,x,w,y,c,h,o,side,act)
    if (k==1) LAUNCH(1,1,0);
    else if (k==6) LAUNCH(6,2,2);
    else if (stride==1) LAUNCH(3,1,1);
    else LAUNCH(3,2,1);
    #undef LAUNCH
    return cudaGetLastError();
}

// One warp owns 32x32 output elements. Stage implicit im2col tiles in half,
// retaining FP32 for the accumulator, bias, SiLU and inter-layer tensors.
template<int K, int S, int P>
__global__ void conv_mixed(const int *counts, const float *x, const half *w,
                           const float *bias, float *y, int c, int h, int o, int side) {
    using namespace nvcuda;
    int id=blockIdx.z;
    if (id>=counts[1] || counts[3]) return;
    constexpr int lda=24, ldb=72; // multiples of eight half elements
    __shared__ __align__(32) half a[64][lda], b[16][ldb];
    __shared__ __align__(32) float tile[64][64];
    int tid=threadIdx.x, wm=tid/64*32, wn=(tid/32%2)*32;
    int m0=blockIdx.y*64, n0=blockIdx.x*64;
    int depth=c*K*K, area=side*side;
    x+=id*c*h*h;
    int pos=n0+tid%64, top=(pos/side)*S-P, left=(pos%side)*S-P;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][2];
    #pragma unroll
    for (int i=0;i<4;i++) wmma::fill_fragment(acc[i/2][i%2],0.f);
    for (int base=0;base<depth;base+=16) {
        #pragma unroll
        for (int j=tid;j<1024;j+=128) {
            int oc=m0+j/16, q=base+j%16, k=base+j/64;
            a[j/16][j%16]=(oc<o && q<depth) ? w[oc*depth+q] : __float2half_rn(0.f);
            int r=top+k/K%K, col=left+k%K;
            float v=0.f;
            if (K==1) {
                if (pos<area && k<depth) v=x[k*area+pos];
            } else if (pos<area && k<depth && (unsigned)r<h && (unsigned)col<h) {
                v=x[(k/(K*K)*h+r)*h+col];
            }
            b[j/64][j%64]=__float2half_rn(v);
        }
        __syncthreads();
        wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> af[2];
        wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> bf[2];
        #pragma unroll
        for (int i=0;i<2;i++) {
            wmma::load_matrix_sync(af[i],&a[wm+i*16][0],lda);
            wmma::load_matrix_sync(bf[i],&b[0][wn+i*16],ldb);
        }
        #pragma unroll
        for (int i=0;i<4;i++)
            wmma::mma_sync(acc[i/2][i%2],af[i/2],bf[i%2],acc[i/2][i%2]);
        __syncthreads();
    }
    #pragma unroll
    for (int i=0;i<4;i++)
        wmma::store_matrix_sync(&tile[wm+i/2*16][wn+i%2*16],acc[i/2][i%2],64,wmma::mem_row_major);
    __syncthreads();
    for (int row=tid/64;row<64 && m0+row<o;row+=2) {
        if (pos>=area) break;
        float v=tile[row][tid%64]+bias[m0+row];
        y[(id*o+m0+row)*area+pos]=v/(1.f+expf(-v));
    }
}

extern "C" int convolution_mixed(const int *counts, const float *x, const half *w,
                                 const float *bias, float *y, int slots, int c, int h,
                                 int o, int side, int k, int stride, cudaStream_t s) {
    dim3 grid((side*side+63)/64,(o+63)/64,slots);
    #define MIXED(K,S,P) conv_mixed<K,S,P><<<grid,128,0,s>>>(counts,x,w,bias,y,c,h,o,side)
    if (k==1 && stride==1) MIXED(1,1,0);
    else if (k==6 && stride==2) MIXED(6,2,2);
    else if (k==3 && stride==1) MIXED(3,1,1);
    else if (k==3 && stride==2) MIXED(3,2,1);
    else return cudaErrorInvalidValue;
    #undef MIXED
    return cudaGetLastError();
}

__global__ void feature(int op, const int *counts, const float *x, const float *other,
                        float *y, int size, int side, int pitch, int offset) {
    int id=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=counts[1] || counts[3] || i>=size) return;
    int r=i/side%side, c=i%side, channel=i/(side*side);
    int j=id*size+i;
    float v;
    if (op==0) v=x[j]+other[j];
    else if (op==1) v=x[j]; // concatenate
    else if (op==2) v=x[id*size/4+(channel*(side/2)+r/2)*(side/2)+c/2];
    else {
        v=x[j];
        for (int a=max(0,r-2); a<=min(side-1,r+2); ++a)
            for (int b=max(0,c-2); b<=min(side-1,c+2); ++b)
                v=fmaxf(v,x[id*size+(channel*side+a)*side+b]);
    }
    y[id*pitch+offset+i]=v;
}

extern "C" int transform(int op, const int *counts, const float *x, const float *other,
                         float *y, int slots, int size, int side, int pitch, int offset,
                         cudaStream_t s) {
    feature<<<dim3((size+255)/256,slots),256,0,s>>>(op,counts,x,other,y,size,side,pitch,offset);
    return cudaGetLastError();
}

__global__ void head(const int *counts, const float *x, const float *anchors, float *raw,
                     int side, int start) {
    int id=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x, hw=side*side;
    if (id>=counts[1] || counts[3] || i>=3*hw) return;
    int a=i/hw, pos=i%hw;
    float *row=raw+(id*6300+start+i)*6;
    for (int k=0; k<6; ++k) {
        float p=1.f/(1.f+expf(-x[((id*3+a)*6+k)*hw+pos]));
        if (k<2) p=(2*p-.5f+(k?pos/side:pos%side))*(320/side);
        else if (k<4) p=4*p*p*anchors[a*2+k-2];
        row[k]=p;
    }
}

extern "C" int decode(const int *counts, const float *x, const float *anchors, float *raw,
                      int slots, int side, int start, cudaStream_t s) {
    head<<<dim3((3*side*side+255)/256,slots),256,0,s>>>(counts,x,anchors,raw,side,start);
    return cudaGetLastError();
}

__global__ void pack(Input in, Batch b, const float *selected, double *packet) {
    packet[0]=*in.seq;
    packet[1]=0;
    for (int i=0; i<4; ++i) packet[i+2]=b.counts[i];
    packet[3]=b.counts[5];
    if (b.counts[3]) return;
    int n=0;
    for (int i=0; i<b.counts[5]; ++i) {
        const float *box=selected+5*i;
        if (!(box[4]>0)) continue;
        double *out=packet+7*(++n);
        for (int k=0; k<4; ++k) out[k]=box[k]+b.origins[2*i+k%2];
        out[4]=box[4];
        for (int k=5; k<7; ++k) out[k]=b.fresh[7*b.indices[i]+k];
    }
    for (int i=0; i<b.counts[2]; ++i) {
        double *out=packet+7*(++n);
        for (int k=0; k<7; ++k) out[k]=b.reuse[7*i+k];
    }
    packet[1]=n;
}

extern "C" int finish(Input in, Batch b, const float *selected, double *packet, cudaStream_t s) {
    pack<<<1,1,0,s>>>(in,b,selected,packet);
    return cudaGetLastError();
}

// Device graphs use the same stream order as the single-lane tracker. Each
// iteration appends to a separate output range before reusing the crop slab.
__global__ void advance(Batch b, int slots, const float *selected, float *all) {
    int *c=b.counts;
    int n=min(slots,c[1]);
    for (int i=0; i<n*5; ++i) all[5*c[4]+i]=selected[i];
    c[4]+=n;
    c[1]-=n;
    if (c[1] && cudaGraphLaunch(cudaGetCurrentGraphExec(),cudaStreamGraphTailLaunch)!=cudaSuccess)
        c[3]=4;
}

__global__ void dispatch(const Batch b, cudaGraphExec_t graph) {
    if (b.counts[1] && cudaGraphLaunch(graph,cudaStreamGraphTailLaunch)!=cudaSuccess)
        b.counts[3]=4;
}

extern "C" int start_batch(Batch b, int slots, const unsigned char *frame, size_t pitch,
                           cudaStream_t s) {
    lad_crop<<<dim3(400,slots),256,0,s>>>(b,frame,pitch);
    return cudaGetLastError();
}

extern "C" int next_batch(Batch b, int slots, const float *selected, float *all, cudaStream_t s) {
    advance<<<1,1,0,s>>>(b,slots,selected,all);
    return cudaGetLastError();
}

extern "C" int schedule(Batch b, cudaGraphExec_t graph, cudaStream_t s) {
    dispatch<<<1,1,0,s>>>(b,graph);
    return cudaGetLastError();
}

extern "C" int begin_capture(cudaStream_t s) {
    return cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal);
}

extern "C" int end_capture(cudaGraphExec_t *out, cudaStream_t s) {
    cudaGraph_t graph=nullptr;
    cudaError_t err=cudaStreamEndCapture(s,&graph);
    if (err!=cudaSuccess) return err;
    err=cudaGraphInstantiateWithFlags(out,graph,cudaGraphInstantiateFlagDeviceLaunch);
    cudaGraphDestroy(graph);
    if (err!=cudaSuccess) return err;
    return cudaGraphUpload(*out,s);
}

extern "C" int replay(cudaGraphExec_t graph, cudaStream_t stream) {
    return cudaGraphLaunch(graph,stream);
}

extern "C" int release_graph(cudaGraphExec_t graph) {
    return cudaGraphExecDestroy(graph);
}

// Only scores strictly above 0.5 can survive the pinned single-class NMS.
// Preserve input order on ties and append a stopping index when space remains.
__global__ void rank_boxes(const int *counts, float *raw, long long *order, float *selected) {
    int id=blockIdx.x;
    raw+=id*6300*6;
    order+=id*6300;
    for (int i=0; i<5; ++i) selected[id*5+i]=0;
    if (id>=counts[1]) {
        raw[4]=raw[5]=0;
        order[0]=0;
        return;
    }
    int n=0, low=0;
    for (int i=0; i<6300; ++i) {
        float score=raw[6*i+4]*raw[6*i+5];
        if (!(score>.5f)) { low=i; continue; }
        int j=n++;
        while (j>0) {
            int prev=order[j-1];
            if (raw[6*prev+4]*raw[6*prev+5]>=score) break;
            order[j]=prev;
            --j;
        }
        order[j]=i;
    }
    if (n<6300) {
        if (!isfinite(raw[low*6+4]*raw[low*6+5])) raw[low*6+4]=raw[low*6+5]=0;
        order[n]=low;
    }
}

extern "C" int rank_batch(const int *counts, float *raw, long long *order, float *selected,
                          int slots, cudaStream_t s) {
    rank_boxes<<<slots,1,0,s>>>(counts,raw,order,selected);
    return cudaGetLastError();
}
