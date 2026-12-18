#include <cuda.h>
#include <ffnvcodec/nvEncodeAPI.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>

static void check(NVENCSTATUS status, const char *op) {
    if (status != NV_ENC_SUCCESS)
        throw std::runtime_error(std::string(op) + " status=" + std::to_string(status));
}

struct Encoder {
    void *library = nullptr, *session = nullptr;
    NV_ENCODE_API_FUNCTION_LIST api{};
    NV_ENC_REGISTERED_PTR registered = nullptr;
    NV_ENC_OUTPUT_PTR output = nullptr;
    FILE *file = nullptr;
    unsigned width, height, pitch;
    ~Encoder() {
        if (output) api.nvEncDestroyBitstreamBuffer(session, output);
        if (registered) api.nvEncUnregisterResource(session, registered);
        if (session) api.nvEncDestroyEncoder(session);
        if (file) fclose(file);
        if (library) dlclose(library);
    }

    void open(const char *path, unsigned w, unsigned h, unsigned stride, void *input, unsigned numerator, unsigned denominator) {
        width = w; height = h; pitch = stride;
        file = fopen(path, "wb");
        if (!file) throw std::runtime_error("Cannot open output");
        setvbuf(file, nullptr, _IONBF, 0);
        CUcontext context = nullptr;
        if (cuCtxGetCurrent(&context) != CUDA_SUCCESS || !context)
            throw std::runtime_error("Missing current CUDA context");
        library = dlopen("libnvidia-encode.so.1", RTLD_NOW);
        if (!library) throw std::runtime_error(dlerror());
        using Create = NVENCSTATUS (*)(NV_ENCODE_API_FUNCTION_LIST *);
        auto create = reinterpret_cast<Create>(dlsym(library, "NvEncodeAPICreateInstance"));
        if (!create) throw std::runtime_error(dlerror());
        api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        check(create(&api), "NvEncodeAPICreateInstance");
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS connection{};
        connection.version = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        connection.device = context;
        connection.deviceType = NV_ENC_DEVICE_TYPE_CUDA;
        connection.apiVersion = NVENCAPI_VERSION;
        check(api.nvEncOpenEncodeSessionEx(&connection, &session), "Open NVENC");

        NV_ENC_PRESET_CONFIG preset{};
        preset.version = NV_ENC_PRESET_CONFIG_VER;
        preset.presetCfg.version = NV_ENC_CONFIG_VER;
        check(api.nvEncGetEncodePresetConfigEx(session, NV_ENC_CODEC_H264_GUID,
            NV_ENC_PRESET_P1_GUID, NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY, &preset), "Get P1 ULL");
        auto &config = preset.presetCfg;
        config.gopLength = 60;
        config.frameIntervalP = 1;
        config.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CBR;
        config.rcParams.averageBitRate = 20000000;
        config.rcParams.maxBitRate = 20000000;
        config.rcParams.vbvBufferSize = 1000000;
        config.rcParams.zeroReorderDelay = 1;
        config.encodeCodecConfig.h264Config.repeatSPSPPS = 1;
        config.encodeCodecConfig.h264Config.idrPeriod = 60;
        NV_ENC_INITIALIZE_PARAMS setup{};
        setup.version = NV_ENC_INITIALIZE_PARAMS_VER;
        setup.encodeGUID = NV_ENC_CODEC_H264_GUID;
        setup.presetGUID = NV_ENC_PRESET_P1_GUID;
        setup.tuningInfo = NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
        setup.encodeWidth = setup.darWidth = w;
        setup.encodeHeight = setup.darHeight = h;
        setup.frameRateNum = numerator;
        setup.frameRateDen = denominator;
        setup.enablePTD = 1;
        setup.encodeConfig = &config;
        check(api.nvEncInitializeEncoder(session, &setup), "Initialize NVENC");
        NV_ENC_REGISTER_RESOURCE resource{};
        resource.version = NV_ENC_REGISTER_RESOURCE_VER;
        resource.resourceType = NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        resource.width = w;
        resource.height = h;
        resource.pitch = stride;
        resource.resourceToRegister = input;
        resource.bufferFormat = NV_ENC_BUFFER_FORMAT_ARGB;
        resource.bufferUsage = NV_ENC_INPUT_IMAGE;
        check(api.nvEncRegisterResource(session, &resource), "Register GPU input");
        registered = resource.registeredResource;
        NV_ENC_CREATE_BITSTREAM_BUFFER bitstream{};
        bitstream.version = NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        check(api.nvEncCreateBitstreamBuffer(session, &bitstream), "Create bitstream");
        output = bitstream.bitstreamBuffer;
    }

    void write(unsigned long long seq, unsigned long long due_ns) {
        NV_ENC_MAP_INPUT_RESOURCE mapped{};
        mapped.version = NV_ENC_MAP_INPUT_RESOURCE_VER;
        mapped.registeredResource = registered;
        check(api.nvEncMapInputResource(session, &mapped), "Map GPU input");
        try {
            NV_ENC_PIC_PARAMS pic{};
            pic.version = NV_ENC_PIC_PARAMS_VER;
            pic.inputWidth = width;
            pic.inputHeight = height;
            pic.inputPitch = pitch;
            pic.inputBuffer = mapped.mappedResource;
            pic.outputBitstream = output;
            pic.bufferFmt = mapped.mappedBufferFmt;
            pic.pictureStruct = NV_ENC_PIC_STRUCT_FRAME;
            pic.inputTimeStamp = seq;
            pic.inputDuration = 1;
            check(api.nvEncEncodePicture(session, &pic), "Encode picture");
            NV_ENC_LOCK_BITSTREAM lock{};
            lock.version = NV_ENC_LOCK_BITSTREAM_VER;
            lock.outputBitstream = output;
            check(api.nvEncLockBitstream(session, &lock), "Lock bitstream");
            std::uint64_t header[] = {seq, due_ns, lock.bitstreamSizeInBytes};
            bool written = fwrite(header, 1, sizeof(header), file) == sizeof(header) &&
                           fwrite(lock.bitstreamBufferPtr, 1, lock.bitstreamSizeInBytes, file)
                           == lock.bitstreamSizeInBytes;
            check(api.nvEncUnlockBitstream(session, output), "Unlock bitstream");
            if (!written) throw std::runtime_error("Cannot write bitstream");
        } catch (...) {
            api.nvEncUnmapInputResource(session, mapped.mappedResource);
            throw;
        }
        check(api.nvEncUnmapInputResource(session, mapped.mappedResource), "Unmap GPU input");
    }

    void finish() {
        NV_ENC_PIC_PARAMS eos{};
        eos.version = NV_ENC_PIC_PARAMS_VER;
        eos.encodePicFlags = NV_ENC_PIC_FLAG_EOS;
        check(api.nvEncEncodePicture(session, &eos), "Finish NVENC");
        if (fflush(file) != 0) throw std::runtime_error("Cannot flush bitstream");
    }
};

extern "C" void *mgmd_encoder_open(const char *path, unsigned w, unsigned h, unsigned stride, void *input, unsigned numerator, unsigned denominator) {
    Encoder *encoder = new Encoder;
    try { encoder->open(path, w, h, stride, input, numerator, denominator); return encoder; }
    catch (const std::exception &e) { fprintf(stderr,"%s\n", e.what()); delete encoder; return nullptr; }
}
extern "C" int mgmd_encoder_write(Encoder *encoder, unsigned long long seq, unsigned long long due_ns) {
    try { encoder->write(seq, due_ns); return 0; }
    catch (const std::exception &e) { fprintf(stderr,"%s\n",e.what()); return -1; }
}
extern "C" int mgmd_encoder_close(Encoder *encoder) {
    int status = 0;
    try { encoder->finish(); }
    catch (const std::exception &e) { fprintf(stderr,"%s\n",e.what()); status = -1; }
    delete encoder;
    return status;
}
