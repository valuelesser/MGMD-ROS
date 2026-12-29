"""Fused MFE for native-resolution CUDA and comparison backends."""
import ctypes as C
import os
from pathlib import Path

import torch
from mgmd_onnx.cuda_mfe import CudaMfe

ROOT = Path(os.environ["MGMD_MFE_LIBRARY_DIR"]) if "MGMD_MFE_LIBRARY_DIR" in os.environ else Path(__file__).resolve().parent
LEVELS = ("tf", "edge", "sparse", "pack", "dual", "score", "solve")
P, I, F = C.c_void_p, C.c_int, C.c_float
lib = C.CDLL(str(ROOT / "edge.so"))
lib.unique_merge.argtypes = [P, I, I, P, P, P, I, P]
lib.sparse_stats.argtypes = [I, I, P, P, P, P, P, I, I, I, F, F, I, P, P]


def call(fn, *args):
    status = fn(*(x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args),
                torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"{fn.__name__}: CUDA error {status}")


def boxes(self, mask, stamp, level, debug=None):
    buf = self.buf_ccl
    ops, capacity = self.resident_regions
    cfg = self.cfg
    h, w = buf.shape
    parent = buf.parents
    n = parent.numel()
    packed = level >= 3
    if packed:
        assert mask.shape == (h, (w+31)//32) and mask.dtype == torch.int32
        assert mask.is_contiguous() and mask.device == parent.device
    else:
        mask = mask.byte().contiguous()
        buf._check_mask(mask)
    assert n < 2**27 and torch.cuda.current_stream() == buf.stream
    active = parent.new_empty(n) if level >= 2 else None
    counts = parent.new_zeros(3) if level >= 2 else None
    call(lib.unique_merge, mask, w, h, parent, active, counts, packed)
    stamp("CCL")
    stats = parent.new_empty((n+1, 6))
    if level == 1:
        call(buf.accumulate, mask, w, h, parent, stats)
        result = ops.select_regions(stats, cfg, capacity, pixels=w*h)
    else:
        roots = parent.new_empty(n)
        low = max(1, cfg.official_area_min or cfg.min_area)
        shift = n.bit_length()
        limit = min(capacity, n+1)
        keys = parent.new_full((max(limit, min(n+1, w*h//low)),),
                               2147483647 << shift, dtype=torch.int64)
        call(lib.sparse_stats, w, n, parent, active, roots, counts, stats, low,
             cfg.max_area, cfg.aspect_filter, cfg.min_aspect, cfg.max_aspect, shift, keys)
        ids = keys.topk(limit, largest=False).values.bitwise_and((1 << shift)-1)
        result = ops._pack_regions(stats, ids, counts[2:])
    if debug is not None:
        debug.append((stats, None if level == 1 else roots[:int(counts[1])]))
    stamp("region_stats")
    return result


def install(variant=None):
    variant = variant or os.getenv("MFE_CASE", "tf")
    level = LEVELS.index(variant)
    print(f"MFE experiment={variant}", flush=True)
    if level:
        CudaMfe._boxes = lambda self, mask, stamp: boxes(self, mask, stamp, level)

    if level >= 3:
        CudaMfe.combine_candidates = combined
    if level >= 4:
        CudaMfe._motion = delta_only
    if level >= 5:
        load_solver()
        CudaMfe._homography = lambda self, t, s: homography(self, t, s, level == 6)


def motion_lib():
    global image
    if image is None:
        image = C.CDLL(str(ROOT / "motion.so"))
        image.pack_bytes.argtypes = image.packed_morph.argtypes = [P, P, I, I, P]
        image.dual_mask.argtypes = [P, P, P, P, P, I, I, I, P]
    return image


image = None


def pack(a):
    h, w = a.shape
    assert a.is_contiguous() and a.dtype in (torch.uint8, torch.bool)
    out = a.new_empty((h, (w+31)//32), dtype=torch.int32)
    call(motion_lib().pack_bytes, a, out, w, h)
    return out


def dual_mask(a, b, threshold):
    h, w = a[0].shape
    out = a[0].new_empty((h, (w+31)//32), dtype=torch.int32)
    call(motion_lib().dual_mask, a[0], b[0], a[1], b[1], out, threshold, w, h)
    return out


def delta_only(self, source, center, h, stamp):
    assert self.warp_diff and self.cfg.adaptive_thresh and self.cfg.median_blur == 5
    delta, partial = self.warp_diff.difference(source, center, h, True)
    stamp("warp")
    return delta, partial.sum(dtype=torch.int64)


def combined(self, a, b, stamp):
    c = self.cfg
    assert c.mode == "3frame_or" and (c.morph_size, c.open_iters, c.close_iters) == (3, 1, 3)
    if isinstance(a, tuple):
        data = dual_mask(a, b, c.threshold)
        stamp("threshold_median")
    else:
        data = pack(a | b)
    call(motion_lib().packed_morph, data, torch.empty_like(data), self.width, self.height)
    stamp("morphology")
    return self._boxes(data, stamp)

# Preserve sampling and final least-squares refinement from cuda_mfe.py at 657d8e3.
def load_solver():
    global solver
    solver = C.CDLL(str(ROOT / "score.so"))
    solver.score.argtypes = [P, P, P, P, P, I, C.c_double, P, I, P, P]
    solver.solve.argtypes = [P, P, P, P, I, P]


def score_mask(parameters, info, src, dst, valid, cutoff):
    scores = torch.empty_like(info)
    keep = torch.empty_like(valid)
    call(solver.score, parameters.contiguous(), info, src.contiguous(), dst.contiguous(),
         valid, len(valid), cutoff, scores, len(info), keep)
    return keep


def homography(self, tracked, status, custom=False):
    src = self.points.reshape(-1, 2).double() / self.scale
    dst = tracked.reshape(-1, 2).double() / self.scale
    valid = status.reshape(-1).bool() & torch.isfinite(dst).all(dim=1)
    dst = torch.where(valid[:, None], dst, 0)
    x, y = dst.unbind(dim=1)
    u, v = src.unbind(dim=1)
    z, one = torch.zeros_like(x), torch.ones_like(x)
    system = torch.stack((torch.stack((x, y, one, z, z, z, -u*x, -u*y), dim=1),
                          torch.stack((z, z, z, x, y, one, -v*x, -v*y), dim=1)), dim=1)
    count = valid.sum()
    order = valid.to(torch.uint8).argsort(descending=True)
    index = order[(self.sample * count.clamp_min(1)).long()]
    a = system[index].reshape(-1, 8, 8)
    b = src[index].reshape(-1, 8, 1)
    if custom:
        parameters = torch.empty_like(b)
        info = valid.new_empty(len(a), dtype=torch.int32)
        call(solver.solve, a.contiguous(), b.contiguous(), parameters, info, len(a))
    else:
        parameters, info = torch.linalg.solve_ex(a, b)
    keep = score_mask(parameters, info, src, dst, valid, (self.cfg.ransac_thresh/self.scale)**2)
    aw = (system * keep[:, None, None]).reshape(-1, 8)
    bw = (src * keep[:, None]).reshape(-1, 1)
    refined, status = torch.linalg.solve_ex(aw.T @ aw, aw.T @ bw)
    h = torch.cat((refined.flatten(), one[:1])).reshape(3, 3)
    scale = self.homography_scale
    h = h * scale[:, None] / scale
    good = (keep.sum() >= self.cfg.min_keypoints) & (status == 0) & torch.isfinite(h).all()
    return torch.where(good, h, self.identity)
