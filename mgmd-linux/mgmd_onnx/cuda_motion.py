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
        self.merge_morphology = getattr(lib, "mgmd_merge_binary_morphology", None)
        if self.merge_morphology is not None:
            self.merge_morphology.argtypes = [ptr, ptr, ptr, ptr, ptr, int_, int_, int_, int_, int_, ptr]
            self.merge_morphology.restype = int_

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

    def merge_morph(self, a, b, size, opening, closing, *, intersect):
        radius = size // 2
        opening, closing = radius * opening, radius * closing
        if (self.merge_morphology is None or not 1 <= (opening or closing) <= 16
                or a.shape != b.shape or a.device != b.device
                or a.dtype != torch.bool or b.dtype != torch.bool
                or not a.is_contiguous() or not b.is_contiguous()):
            return None
        h, w = a.shape
        scratch = torch.empty_like(a)
        temp = torch.empty_like(a)
        output = torch.empty_like(a)
        stream = torch.cuda.current_stream(a.device)
        self.check(self.merge_morphology(a.data_ptr(), b.data_ptr(), scratch.data_ptr(),
                                         temp.data_ptr(), output.data_ptr(), w, h, opening, closing,
                                         intersect, stream.cuda_stream))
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
