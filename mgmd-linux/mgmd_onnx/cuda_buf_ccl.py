"""Device-buffer interface to the standalone eight-connected labeler."""

import ctypes as C

import torch


class BufCcl:
    def __init__(self, path, width, height, stream):
        self.library = C.CDLL(path)
        self.label = self.library.mgmd_buf_ccl
        self.label.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p,
                               C.c_void_p, C.c_void_p]
        self.label.restype = C.c_int
        self.merge = getattr(self.library, "mgmd_buf_merge", None)
        self.accumulate = getattr(self.library, "mgmd_buf_region_stats", None)
        self.supports_regions = self.merge is not None and self.accumulate is not None
        if self.supports_regions:
            ptr = C.c_void_p
            self.merge.argtypes = [ptr, C.c_int, C.c_int, ptr, ptr]
            self.merge.restype = C.c_int
            self.accumulate.argtypes = [ptr, C.c_int, C.c_int, ptr, ptr, ptr]
            self.accumulate.restype = C.c_int
        self.stream = stream
        self.shape = (height, width)
        self.labels = None
        self.parents = torch.empty(((height + 1) // 2, (width + 1) // 2),
                                   device=stream.device, dtype=torch.int32)

    def _check_mask(self, mask):
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("BUF labeling must run on its creation stream")
        if (mask.shape != self.shape or mask.dtype != torch.uint8
                or mask.device != self.parents.device or not mask.is_contiguous()):
            raise ValueError("BUF requires a contiguous CUDA uint8 mask of the configured size")

    def __call__(self, mask):
        self._check_mask(mask)
        if self.labels is None:
            self.labels = mask.new_empty(self.shape, dtype=torch.int32)
        h, w = mask.shape
        status = self.label(mask.data_ptr(), w, h, self.parents.data_ptr(),
                            self.labels.data_ptr(), self.stream.cuda_stream)
        if status:
            raise RuntimeError(f"BUF connected components failed with CUDA status {status}")
        return self.labels

    def region_stats(self, mask, stamp):
        self._check_mask(mask)
        h, w = self.shape
        inputs = (mask.data_ptr(), w, h, self.parents.data_ptr())
        stream = self.stream.cuda_stream
        status = self.merge(*inputs, stream)
        if status:
            raise RuntimeError(f"BUF merge failed with CUDA status {status}")
        stamp("CCL")
        stats = mask.new_empty((self.parents.numel() + 1, 6), dtype=torch.int32)
        status = self.accumulate(*inputs, stats.data_ptr(), stream)
        if status:
            raise RuntimeError(f"BUF region statistics failed with CUDA status {status}")
        return stats
