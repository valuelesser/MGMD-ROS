"""CUDA binary morphology and fused OpenCV-compatible warp/difference."""
import ctypes as C

import torch


class CudaMotion:
    def __init__(self, library):
        lib = C.CDLL(library)
        ptr, int_, size = C.c_void_p, C.c_int, C.c_size_t
        self.morphology = lib.mgmd_binary_morphology
        self.morphology.argtypes = [ptr, ptr, ptr, ptr, int_, int_, int_, int_, ptr]
        self.warp_diff = lib.mgmd_warp_diff
        self.warp_diff.argtypes = [ptr, size, ptr, size, ptr, ptr, ptr, int_, int_, ptr]
        self.threshold = lib.mgmd_threshold_mask
        self.threshold.argtypes = [ptr, ptr, ptr, int_, int_, int_, int_, ptr]
        for fn in (self.morphology, self.warp_diff, self.threshold):
            fn.restype = int_

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"CUDA MFE image operation failed with status {status}")

    def morph(self, mask, size, opening, closing):
        h, w = mask.shape
        scratch = torch.empty_like(mask)
        temp = torch.empty_like(mask)
        output = torch.empty_like(mask)
        radius = size // 2
        stream = torch.cuda.current_stream(mask.device)
        self.check(self.morphology(mask.data_ptr(), scratch.data_ptr(), temp.data_ptr(),
                                  output.data_ptr(), w, h, radius * opening, radius * closing,
                                  stream.cuda_stream))
        return output

    def difference(self, source, center, matrix, adaptive):
        h, w = source.shape
        delta = source.new_empty((h, w), dtype=torch.int16)
        partial = source.new_empty(((w + 31) // 32 * ((h + 7) // 8),), dtype=torch.int32) if adaptive else None
        stream = torch.cuda.current_stream(source.device)
        matrix = matrix.float().contiguous()
        self.check(self.warp_diff(source.data_ptr(), source.stride(0), center.data_ptr(),
                                 center.stride(0), matrix.data_ptr(), delta.data_ptr(),
                                 partial.data_ptr() if adaptive else None, w, h, stream.cuda_stream))
        return delta, partial

    def mask(self, delta, partial, cfg):
        h, w = delta.shape
        total = partial.sum(dtype=torch.int64) if partial is not None else None
        output = delta.new_empty((h, w), dtype=torch.bool)
        stream = torch.cuda.current_stream(delta.device)
        self.check(self.threshold(delta.data_ptr(), total.data_ptr() if total is not None else None,
                                  output.data_ptr(), cfg.threshold, cfg.median_blur, w, h, stream.cuda_stream))
        return output
