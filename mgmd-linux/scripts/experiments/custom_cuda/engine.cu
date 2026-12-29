// FP32 reference engine for the two pinned MGMD exports. All launches share
// one stream. Only the kernels inspect actual track and detection counts.
#include "../lad_tensorrt/crop.cu"

struct Input {
    const double *boxes;
    const long long *ids;
    const int *n, *status;
    const double *prev;
    const long long *seq;
    int capacity, slots;
};
struct Batch {
    int *counts; // fresh, LAD, reused, error
    double *fresh, *reuse; // xyxy, confidence, id, streak
    float *crops, *logits;
    int *indices;
    int *origins;
    float *images;
};

__global__ void route(Input in, Batch b) {
    int *c = b.counts;
    for (int k=0; k<4; ++k) c[k]=0;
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

__global__ void compact(Batch b, int slots, int width, int height) {
    int n=0;
    for (int i=0; i<b.counts[0]; ++i) {
        // P(class=1) >= 0.5 for two finite logits.
        if (!(b.logits[2*i+1] >= b.logits[2*i])) continue;
        if (n < slots) {
            b.indices[n]=i;
            const double *box=b.fresh+7*i;
            for (int k=0; k<2; ++k) {
                int p=__double2int_rn((box[k]+box[k+2])*0.5-160);
                b.origins[2*n+k]=max(0,min(p,(k?height:width)-320));
            }
        }
        ++n;
    }
    if (n>slots) b.counts[3]=4; // reject entire window, never publish partial rows
    b.counts[1]=n;
}

__global__ void lad_crop(Batch b, const unsigned char *frame, size_t pitch) {
    int id=blockIdx.y;
    if (id>=b.counts[1] || b.counts[3]) return;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int x=b.origins[2*id]+i%320, y=b.origins[2*id+1]+i/320;
    for (int k=0; k<3; ++k)
        b.images[(id*3+k)*102400+i]=frame[y*pitch+3*x+2-k]/255.f;
}

extern "C" int prepare(Input in, Batch b, const unsigned char *frame, int width,
                       int height, size_t pitch, const float *w, cudaStream_t s) {
    route<<<1,1,0,s>>>(in,b);
    lac_crop<<<in.capacity,128,0,s>>>(frame,width,height,pitch,b.fresh,7,b.crops,b.counts);
    lac<<<in.capacity,256,0,s>>>(b,w);
    compact<<<1,1,0,s>>>(b,in.slots,width,height);
    lad_crop<<<dim3(400,in.slots),256,0,s>>>(b,frame,pitch);
    return cudaGetLastError();
}

// One 16x16 output tile per block, implicit im2col in shared memory.
template<int K, int S, int P>
__global__ void conv(const int *counts, const float *x, const float *w,
                     float *y, int c, int h, int o, int side, int activate) {
    int id=blockIdx.z;
    if (id>=counts[1] || counts[3]) return;
    int tx=threadIdx.x, ty=threadIdx.y;
    int pos=blockIdx.x*16+tx, oc=blockIdx.y*16+ty;
    int depth=c*K*K, area=side*side;
    x+=id*c*h*h;
    __shared__ float a[16][16], b[16][16];
    float sum=0;
    for (int base=0; base<depth; base+=16) {
        int k=base+ty;
        int r=(pos/side)*S-P+k/K%K, col=(pos%side)*S-P+k%K;
        bool valid=k<depth && pos<area && (unsigned)r<h && (unsigned)col<h;
        b[ty][tx]=valid ? x[(k/(K*K)*h+r)*h+col] : 0;
        a[ty][tx]=oc<o && base+tx<depth ? w[oc*depth+base+tx] : 0;
        __syncthreads();
        #pragma unroll
        for (int t=0; t<16; ++t) sum=fmaf(a[ty][t],b[t][tx],sum);
        __syncthreads();
    }
    if (oc<o && pos<area) {
        sum+=w[depth*o+oc];
        y[(id*o+oc)*area+pos]=activate ? sum/(1.f+expf(-sum)) : sum;
    }
}

extern "C" int convolution(const int *counts, const float *x, const float *w, float *y,
                           int slots, int c, int h, int o, int side, int k, int stride,
                           int act, cudaStream_t s) {
    dim3 grid((side*side+15)/16,(o+15)/16,slots), block(16,16);
    #define LAUNCH(K,S,P) conv<K,S,P><<<grid,block,0,s>>>(counts,x,w,y,c,h,o,side,act)
    if (k==1) LAUNCH(1,1,0);
    else if (k==6) LAUNCH(6,2,2);
    else if (stride==1) LAUNCH(3,1,1);
    else LAUNCH(3,2,1);
    #undef LAUNCH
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
    if (b.counts[3]) return;
    int n=0;
    for (int i=0; i<b.counts[1]; ++i) {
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
