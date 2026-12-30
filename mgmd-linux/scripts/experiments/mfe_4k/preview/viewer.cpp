#include <cuda_runtime.h>
#include <cuda.h>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
}
#include <cerrno>
#include <cstdint>
#include <cstring>

// NVENC's default ARGB input uses limited-range BT.601. Convert the decoded
// NV12 surface in its owning FFmpeg CUDA context before handing RGB to Qt.
__device__ uint8_t clip(int v) { return min(255, max(0, (v+128) >> 8)); }

__global__ void nv12_rgb(const uint8_t *y, const uint8_t *uv, int pitchY, int pitchUV,
                         uint8_t *rgb, int width, int height) {
    int x = blockIdx.x*blockDim.x + threadIdx.x;
    int row = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= width || row >= height) return;
    int l = 298*(int(y[row*pitchY+x])-16);
    uv += (row/2)*pitchUV + (x & ~1);
    int u = int(uv[0])-128, v = int(uv[1])-128;
    rgb += 3*(row*width+x);
    rgb[0] = clip(l+409*v);
    rgb[1] = clip(l-100*u-208*v);
    rgb[2] = clip(l+516*u);
}

static AVPixelFormat choose_cuda(AVCodecContext *, const AVPixelFormat *formats) {
    for (; *formats != AV_PIX_FMT_NONE; ++formats)
        if (*formats == AV_PIX_FMT_CUDA) return *formats;
    return AV_PIX_FMT_NONE;
}

struct ViewerDecoder {
    AVCodecContext *context = nullptr;
    AVPacket *packet = nullptr;
    AVFrame *frame = nullptr;
    CUcontext device = nullptr;
    uint8_t *output = nullptr;
    size_t capacity = 0;

    ~ViewerDecoder() {
        if (output && cuCtxPushCurrent(device) == CUDA_SUCCESS) {
            cudaFree(output);
            CUcontext popped;
            cuCtxPopCurrent(&popped);
        }
        av_frame_free(&frame);
        av_packet_free(&packet);
        avcodec_free_context(&context);
    }

    bool open() {
        const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_H264);
        if (!codec) return false;
        context = avcodec_alloc_context3(codec);
        packet = av_packet_alloc();
        frame = av_frame_alloc();
        if (!context || !packet || !frame) return false;
        if (av_hwdevice_ctx_create(&context->hw_device_ctx, AV_HWDEVICE_TYPE_CUDA,
                                   nullptr, nullptr, 0) < 0) return false;
        auto *hw = reinterpret_cast<AVHWDeviceContext*>(context->hw_device_ctx->data);
        device = static_cast<AVCUDADeviceContext*>(hw->hwctx)->cuda_ctx;
        context->get_format = choose_cuda;
        context->thread_count = 1;
        context->flags |= AV_CODEC_FLAG_LOW_DELAY;
        return avcodec_open2(context, codec, nullptr) >= 0;
    }

    int send(const uint8_t *data, int size, int64_t seq) {
        if (!data) return avcodec_send_packet(context, nullptr);
        int status = av_new_packet(packet, size);
        if (status < 0) return status;
        memcpy(packet->data, data, size);
        packet->pts = seq;
        status = avcodec_send_packet(context, packet);
        av_packet_unref(packet);
        return status;
    }

    int convert(uint8_t *rgb, int w, int h) {
        size_t bytes = size_t(w)*h*3;
        if (capacity < bytes) {
            if (output) cudaFree(output);
            output = nullptr;
            capacity = 0;
            if (cudaMalloc(&output, bytes) != cudaSuccess) return AVERROR(ENOMEM);
            capacity = bytes;
        }
        nv12_rgb<<<dim3((w+31)/32,(h+7)/8),dim3(32,8)>>>(
            frame->data[0],frame->data[1],frame->linesize[0],frame->linesize[1],output,w,h);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpy(rgb,output,bytes,cudaMemcpyDeviceToHost) != cudaSuccess) return AVERROR(EIO);
        return 1;
    }

    int receive(uint8_t *rgb, int w, int h, int64_t *seq) {
        int status = avcodec_receive_frame(context, frame);
        if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return 0;
        if (status < 0) return status;
        auto *pool = frame->hw_frames_ctx ?
            reinterpret_cast<AVHWFramesContext*>(frame->hw_frames_ctx->data) : nullptr;
        if (!pool || frame->format != AV_PIX_FMT_CUDA || pool->sw_format != AV_PIX_FMT_NV12 ||
            frame->width != w || frame->height != h || w%4 || h%2) {
            av_frame_unref(frame);
            return AVERROR(EINVAL);
        }
        status = AVERROR(EIO);
        if (cuCtxPushCurrent(device) == CUDA_SUCCESS) {
            status = convert(rgb,w,h);
            CUcontext popped;
            if (cuCtxPopCurrent(&popped) != CUDA_SUCCESS) status = AVERROR(EIO);
        }
        *seq = frame->pts;
        av_frame_unref(frame);
        return status;
    }
};

extern "C" ViewerDecoder *viewer_open_nvdec() {
    auto *decoder = new ViewerDecoder;
    if (decoder->open()) return decoder;
    delete decoder;
    return nullptr;
}
extern "C" int viewer_send(ViewerDecoder *decoder, const uint8_t *data, int size, int64_t seq) {
    return decoder->send(data, size, seq);
}
extern "C" int viewer_receive(ViewerDecoder *decoder, uint8_t *rgb, int w, int h, int64_t *seq) {
    return decoder->receive(rgb, w, h, seq);
}
extern "C" void viewer_close(ViewerDecoder *decoder) { delete decoder; }
