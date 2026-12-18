extern "C" {
#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
}
#include <cerrno>
#include <cstdint>
#include <cstring>

struct ViewerDecoder {
    AVCodecContext *context = nullptr;
    AVPacket *packet = nullptr;
    AVFrame *frame = nullptr;
    SwsContext *scaler = nullptr;

    ~ViewerDecoder() {
        sws_freeContext(scaler);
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
        context->thread_count = 3;
        context->thread_type = FF_THREAD_SLICE;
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

    int receive(uint8_t *rgb, int w, int h, int64_t *seq) {
        int status = avcodec_receive_frame(context, frame);
        if (status == AVERROR(EAGAIN) || status == AVERROR_EOF) return 0;
        if (status < 0) return status;
        scaler = sws_getCachedContext(scaler, frame->width, frame->height,
            static_cast<AVPixelFormat>(frame->format), w, h, AV_PIX_FMT_RGB24,
            SWS_FAST_BILINEAR, nullptr, nullptr, nullptr);
        if (!scaler) { av_frame_unref(frame); return AVERROR(ENOMEM); }
        uint8_t *dst[] = {rgb, nullptr, nullptr, nullptr};
        int stride[] = {3 * w, 0, 0, 0};
        status = sws_scale(scaler, frame->data, frame->linesize, 0, frame->height, dst, stride);
        *seq = frame->pts;
        av_frame_unref(frame);
        return status == h ? 1 : AVERROR(EIO);
    }
};

extern "C" ViewerDecoder *viewer_open() {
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
