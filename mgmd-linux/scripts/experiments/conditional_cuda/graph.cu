// Experiment B. Capture TensorRT enqueues once, then let device counts drive the graph.
#include "../lad_tensorrt/crop.cu"
#include "../../../mgmd_onnx/resident_ops.cu"
#include <cstdio>

#if CUDART_VERSION < 12040
#error "Conditional graphs require CUDA 12.4 or later. Set MGMD_GRAPH_CUDA_HOME."
#endif

constexpr int chunk = 64;
struct Row {
    double xyxy[4], score, id, streak;
};
struct State {
    int fresh, active, reused, error, lac_offset, lad_offset;
    int calls[5];
};
struct Buffers {
    const unsigned char *image;
    const double *boxes;
    const long long *ids;
    const int *count, *status;
    const long long *seq;
    Row *previous, *packet, *fresh, *reuse;
    State *state;
    double *tiles;
    int *index, *origins;
    float *crops, *logits, *images, *raw;
    long long *order;
    float *selected, *results;
    int width, height, capacity;
};
struct Conditions { cudaGraphConditionalHandle gate[5]; };
struct Heads { const float2 *data[9]; };

// Model buffers are null for disabled stages. No conditional node or TensorRT
// context is created for those stages.
__device__ void schedule(Conditions h, int left) {
    cudaGraphSetConditional(h.gate[4], left >= 4);
    for (int i=1; i<4; ++i) cudaGraphSetConditional(h.gate[i], left == i);
}

__device__ void accept(Buffers b, int i) {
    int slot = b.state->active++;
    b.index[slot] = i;
    if (!b.images) return;
    const Row &r = b.fresh[i];
    for (int k=0; k<2; ++k) {
        int p = __double2int_rn((r.xyxy[k]+r.xyxy[k+2])*.5-160);
        b.origins[2*slot+k] = max(0, min(p, (k ? b.height : b.width)-320));
    }
}

__global__ void route(Buffers b, Conditions h) {
    State &s = *b.state;
    s = {};
    if (*b.status || *b.count < 0 || *b.count > b.capacity) {
        s.error = *b.status ? *b.status : 3;
        return;
    }
    const int previous_count = b.logits && b.images ? int(b.previous[0].xyxy[1]) : 0;
    for (int i=0; i<*b.count; ++i) {
        const Row *old = nullptr;
        for (int j=1; j<=previous_count; ++j)
            if (b.previous[j].id == b.ids[i]) { old = b.previous+j; break; }
        bool reuse = old && old->streak >= 3;
        Row &r = reuse ? b.reuse[s.reused++] : b.fresh[s.fresh++];
        for (int k=0; k<4; ++k) r.xyxy[k] = b.boxes[4*i+k];
        r.score = reuse ? old->score : 0;
        r.id = b.ids[i];
        r.streak = reuse ? 3 : (old && b.previous[0].xyxy[0]+1 == *b.seq ? old->streak+1 : 1);
        if (!b.logits) accept(b, i);
    }
    if (b.logits) cudaGraphSetConditional(h.gate[0], s.fresh != 0);
    else if (b.images) schedule(h, s.active);
}

__global__ void gather(Buffers b) {
    int i = b.state->lac_offset + threadIdx.x;
    for (int k=0; k<4; ++k)
        b.tiles[4*threadIdx.x+k] = i < b.state->fresh ? b.fresh[i].xyxy[k] : 0;
}

__global__ void compact(Buffers b, Conditions h) {
    State &s = *b.state;
    ++s.calls[0];
    for (int j=0; j<chunk && s.lac_offset<s.fresh; ++j, ++s.lac_offset) {
        // Equivalent to softmax(class 1) >= .5 for the two finite logits.
        if (!(b.logits[2*j+1] >= b.logits[2*j])) continue;
        if (!b.images)
            b.fresh[s.lac_offset].score = 1.0/(1.0+exp(double(b.logits[2*j])-b.logits[2*j+1]));
        accept(b, s.lac_offset);
    }
    cudaGraphSetConditional(h.gate[0], s.lac_offset < s.fresh);
    if (b.images && s.lac_offset == s.fresh) schedule(h, s.active);
}

__global__ void lad_crop(Buffers b) {
    int j = blockIdx.y, i = blockIdx.x*blockDim.x+threadIdx.x;
    int row = b.state->lad_offset+j;
    int x = b.origins[2*row]+i%320, y = b.origins[2*row+1]+i/320;
    for (int k=0; k<3; ++k)
        b.images[(j*3+k)*102400+i] = b.image[(y*b.width+x)*3+2-k]/255.f;
}

// Join the nine split heads. Compact only scores above the NMS cutoff,
// then stable-sort that short list. Equal scores retain prediction order.
__global__ void join_heads(Buffers b, Heads heads) {
    int j = blockIdx.x;
    float *raw = b.raw+j*6301*6;
    long long *order = b.order+j*6300;
    using Scan = cub::BlockScan<int,256>;
    __shared__ Scan::TempStorage scratch;
    __shared__ int size;
    if (!threadIdx.x) {
        size = 0;
        for (int k=0; k<5; ++k) b.selected[5*j+k] = 0;
    }
    __syncthreads();
    for (int base=0; base<6300; base+=256) {
        int i = base+threadIdx.x, valid = 0;
        if (i<6300) {
            int scale = i<4800 ? 0 : (i<6000 ? 1 : 2);
            int idx = j*(4800 >> (2*scale)) + i - (scale==0 ? 0 : scale==1 ? 4800 : 6000);
            for (int k=0; k<3; ++k)
                reinterpret_cast<float2*>(raw)[3*i+k] = heads.data[3*scale+k][idx];
            valid = raw[6*i+4]*raw[6*i+5] > .5f;
        }
        int rank, total;
        Scan(scratch).ExclusiveSum(valid, rank, total);
        if (valid) order[size+rank] = i;
        __syncthreads();
        if (!threadIdx.x) size += total;
        __syncthreads();
    }
    if (threadIdx.x) return;
    for (int i=1; i<size; ++i) {
        int id = order[i], k = i;
        float score = raw[6*id+4]*raw[6*id+5];
        while (k && raw[6*order[k-1]+4]*raw[6*order[k-1]+5] < score) {
            order[k] = order[k-1];
            --k;
        }
        order[k] = id;
    }
    // The original select_box stops at the first score <= threshold.
    if (size<6300) {
        raw[6*6300+4] = raw[6*6300+5] = 0;
        order[size] = 6300;
    }
}

__global__ void advance(Buffers b, Conditions h, int n) {
    State &s = *b.state;
    ++s.calls[n];
    for (int i=0; i<5*n; ++i) b.results[5*s.lad_offset+i] = b.selected[i];
    s.lad_offset += n;
    if (n==4) schedule(h, s.active-s.lad_offset);
}

__global__ void publish(Buffers b) {
    State &s = *b.state;
    if (b.images && s.lad_offset != s.active) s.error = 4;
    int n = 0;
    if (!s.error) {
        for (int i=0; i<s.active; ++i) {
            Row r = b.fresh[b.index[i]];
            if (b.images) {
                const float *box = b.results+5*i;
                if (!(box[4]>0)) continue;
                for (int k=0; k<4; ++k) r.xyxy[k] = box[k]+b.origins[2*i+k%2];
                r.score = box[4];
            }
            b.packet[++n] = r;
        }
        for (int i=0; i<s.reused; ++i) b.packet[++n] = b.reuse[i];
    }
    b.packet[0] = {{double(*b.seq), double(n), double(s.fresh), double(s.active)},
                   double(s.reused), double(s.error), double(s.calls[0])};
    if (!s.error && b.logits && b.images)
        for (int i=0; i<=n; ++i) b.previous[i] = b.packet[i];
}

#define CHECK(expr) do { cudaError_t e = (expr); if (e != cudaSuccess) { \
    fprintf(stderr, "graph.cu:%d %s: %s\n", __LINE__, #expr, cudaGetErrorString(e)); \
    return e; } } while (0)

struct Capture {
    cudaGraph_t graph = nullptr;
    cudaStream_t stream;
    bool active = false;
    ~Capture() {
        cudaGraph_t out;
        if (active) cudaStreamEndCapture(stream, &out);
        if (graph) cudaGraphDestroy(graph);
    }
    cudaError_t begin(cudaGraph_t target, cudaGraphNode_t *after=nullptr) {
        CHECK(cudaStreamBeginCaptureToGraph(stream,target,after,nullptr,after ? 1 : 0,
                                            cudaStreamCaptureModeThreadLocal));
        active = true;
        return cudaSuccess;
    }
    cudaError_t end() {
        cudaGraph_t out;
        active = false;
        return cudaStreamEndCapture(stream,&out);
    }
};

// enqueue is invoked only while building the graph. No host callback nodes.
extern "C" int build_modes(cudaGraphExec_t *exec, cudaStream_t stream, Buffers b,
                     const Heads *heads, int (*enqueue)(int), cudaEvent_t classified) {
    Capture c;
    c.stream = stream;
    CHECK(cudaGraphCreate(&c.graph,0));
    Conditions h{};
    auto enabled = [&](int n) { return n ? b.images != nullptr : b.logits != nullptr; };
    for (int n=0; n<5; ++n)
        if (enabled(n))
            CHECK(cudaGraphConditionalHandleCreate(&h.gate[n],c.graph,0,cudaGraphCondAssignDefault));
    CHECK(c.begin(c.graph));
    route<<<1,1,0,stream>>>(b,h);
    CHECK(c.end());
    cudaGraphNode_t tail;
    size_t one = 1;
    CHECK(cudaGraphGetNodes(c.graph,&tail,&one));
    for (int n : {0,4,3,2,1}) {
        if (!enabled(n)) continue;
        cudaGraphNodeParams p{};
        p.type = cudaGraphNodeTypeConditional;
        p.conditional.handle = h.gate[n];
        p.conditional.type = n==0 || n==4 ? cudaGraphCondTypeWhile : cudaGraphCondTypeIf;
        p.conditional.size = 1;
        cudaGraphNode_t node;
        CHECK(cudaGraphAddNode(&node,c.graph,&tail,1,&p));
        tail = node;
        CHECK(c.begin(p.conditional.phGraph_out[0]));
        if (!n) {
            gather<<<1,chunk,0,stream>>>(b);
            lac_crop<<<chunk,128,0,stream>>>(b.image,b.width,b.height,3*b.width,b.tiles,4,b.crops);
            if (!enqueue(0)) return -1;
            compact<<<1,1,0,stream>>>(b,h);
        } else {
            lad_crop<<<dim3(400,n),256,0,stream>>>(b);
            if (!enqueue(n)) return -1;
            join_heads<<<n,256,0,stream>>>(b,heads[n-1]);
            for (int i=0; i<n; ++i)
                select_box<<<1,1,0,stream>>>(b.raw+i*6301*6,b.order+i*6300,6300,.5f,b.selected+i*5);
            advance<<<1,1,0,stream>>>(b,h,n);
        }
        CHECK(cudaGetLastError());
        CHECK(c.end());
        if (n==0 && classified) {
            cudaGraphNode_t mark;
            CHECK(cudaGraphAddEventRecordNode(&mark,c.graph,&tail,1,classified));
            tail = mark;
        }
    }
    CHECK(c.begin(c.graph,&tail));
    publish<<<1,1,0,stream>>>(b);
    CHECK(c.end());
    CHECK(cudaGraphInstantiate(exec,c.graph,0));
    return 0;
}

extern "C" int replay(cudaGraphExec_t exec, cudaStream_t s) { return cudaGraphLaunch(exec,s); }
extern "C" int release(cudaGraphExec_t exec) { return cudaGraphExecDestroy(exec); }
