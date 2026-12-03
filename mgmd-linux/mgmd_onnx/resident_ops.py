"""Experimental CUDA interfaces for bounded MFE output and LAD postprocessing."""
import ctypes as C

import torch


class ResidentOps:
    def __init__(self, library, split_head=False):
        self.split_head = split_head
        self.lib = C.CDLL(library)
        ptr = C.c_void_p
        self.lib.mgmd_host_pointer.argtypes = [C.POINTER(ptr), ptr]
        self.lib.mgmd_regions.argtypes = [ptr, C.c_int, C.c_int, ptr, C.c_int, ptr]
        self.collect_regions = getattr(self.lib, "mgmd_collect_regions", None)
        if self.collect_regions is not None:
            integer, floating = C.c_int, C.c_float
            self.collect_regions.argtypes = [ptr, integer, integer, integer, integer,
                                             floating, floating, integer, ptr, ptr, ptr]
            self.collect_regions.restype = C.c_int
        self.lib.mgmd_select_box.argtypes = [ptr, ptr, C.c_int, C.c_float, ptr, ptr]

    def mapped_text(self, tensor):
        pointer = C.c_void_p()
        if not tensor.is_pinned() or self.lib.mgmd_host_pointer(C.byref(pointer), tensor.data_ptr()):
            raise RuntimeError("HUD layout needs mapped pinned host memory")
        return pointer.value

    def regions(self, labels, cfg, capacity):
        if (labels.ndim != 2 or not labels.is_cuda or labels.dtype != torch.int32
                or not labels.is_contiguous() or capacity < 1):
            raise ValueError("Expected packed CUDA BUF labels and positive capacity")
        h, w = labels.shape
        size = (h + 1) // 2 * ((w + 1) // 2) + 1
        stats = labels.new_empty((size, 6))
        stream = torch.cuda.current_stream().cuda_stream
        if self.lib.mgmd_regions(labels.data_ptr(), w, h, stats.data_ptr(), size, stream):
            raise RuntimeError("CUDA region extraction failed")
        return self.select_regions(stats, cfg, capacity, pixels=h * w)

    def select_regions(self, stats, cfg, capacity, *, pixels=None):
        min_area = max(1, cfg.official_area_min or cfg.min_area)
        if (self.collect_regions is None or pixels is None
                or (cfg.aspect_filter and torch.get_default_dtype() != torch.float32)
                or not (min_area <= 2147483647 and -2147483648 <= cfg.max_area <= 2147483647)):
            return self._select_regions_torch(stats, cfg, capacity)

        slots = len(stats)
        limit = min(capacity, slots)
        slot_bits = (slots - 1).bit_length()
        # Every qualifying component owns at least min_area distinct mask pixels.
        key_capacity = max(limit, min(slots, pixels // min_area))
        # Padding sorts after every valid first pixel and decodes to slot zero.
        keys = stats.new_full((key_capacity,), 2147483647 << slot_bits, dtype=torch.int64)
        count = stats.new_zeros((1,))
        stream = torch.cuda.current_stream().cuda_stream
        status = self.collect_regions(
            stats.data_ptr(), slots, min_area, cfg.max_area, cfg.aspect_filter,
            cfg.min_aspect, cfg.max_aspect, slot_bits, keys.data_ptr(), count.data_ptr(), stream,
        )
        if status:
            raise RuntimeError(f"CUDA region collection failed with status {status}")
        order = keys.topk(limit, largest=False).values
        ids = order.bitwise_and((1 << slot_bits) - 1)
        return self._pack_regions(stats, ids, count)

    @staticmethod
    def _select_regions_torch(stats, cfg, capacity):
        area, first, left, top, right, bottom = stats.unbind(1)
        keep = area >= max(1, cfg.official_area_min or cfg.min_area)
        if cfg.max_area:
            keep &= area <= cfg.max_area
        if cfg.aspect_filter:
            width, height = right - left + 1, bottom - top + 1
            keep &= (width >= cfg.min_aspect * height) & (width <= cfg.max_aspect * height)
        count = keep.sum(dtype=torch.int32).reshape(1)
        _, ids = first.masked_fill(~keep, 2147483647).topk(min(capacity, len(stats)), largest=False)
        return ResidentOps._pack_regions(stats, ids, count)

    @staticmethod
    def _pack_regions(stats, ids, count):
        _, _, left, top, right, bottom = stats.unbind(1)
        boxes = torch.stack((left[ids], top[ids], right[ids] + 1, bottom[ids] + 1), 1).double()
        scores = ((right[ids] - left[ids] + 1) * (bottom[ids] - top[ids] + 1)).double()
        return boxes, scores, count

    def select_box(self, raw, threshold):
        if (raw.shape != (1, 6300, 6) or raw.dtype != torch.float32
                or not raw.is_cuda or not raw.is_contiguous()):
            raise ValueError("Expected the 320px single-class LAD output")
        scores = raw[0, :, 4] * raw[0, :, 5]
        order = scores.argsort(descending=True, stable=True)
        out = raw.new_zeros((1, 5))
        if self.lib.mgmd_select_box(raw.data_ptr(), order.data_ptr(), len(order), threshold,
                                    out.data_ptr(), torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("CUDA NMS failed")
        return out
