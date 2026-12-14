"""Paired component timings on identical inputs. No concurrent end-to-end replay."""
import json

import cv2
import numpy as np
import torch

import mfe_experiment as exp
from check_cases import ROOT, cfg, CudaMfe, library, ops, BufCcl, noop, motion, pack


def measure(fn):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    fn()
    end.record()
    return begin, end


def packed(data):
    exp.call(exp.motion_lib().packed_morph, data, torch.empty_like(data), 3840, 2160)
    return data


def post(mfe, mask, level):
    if level == 0:
        return mfe._boxes(mask, noop)
    return exp.boxes(mfe, mask, noop, level)


def profile(clip, graphs, mfe):
    cap = cv2.VideoCapture(f"/tmp/mgmd-ard-30-phantom{clip}.mp4")
    frames, times = [], {}
    for i in range(46):
        ok, frame = cap.read()
        assert ok
        frames.append(mfe.to_gray(torch.as_tensor(frame, device="cuda")))
        if len(frames) < 3:
            continue
        inputs, diffs = [], []
        for source in (frames[0], frames[2]):
            h, tracked, status = mfe._estimate(source, frames[1], noop)
            inputs.append((mfe._tensor(tracked, "<f4", 2).clone(), mfe._tensor(status, "|u1").clone()))
            diffs.append(motion.difference(source, frames[1], h, True))
        a, b = diffs
        ma, mb = motion.mask(*a, cfg), motion.mask(*b, cfg)
        mask = motion.morph(ma | mb, 3, 1, 3).byte()
        bits = pack(mask)

        def dual():
            return exp.dual_mask((a[0], a[1].sum()), (b[0], b[1].sum()), cfg.threshold)

        tasks = {
            "base_boxes": lambda: post(mfe, mask, 0),
            "edge_boxes": lambda: post(mfe, mask, 1),
            "sparse_boxes": lambda: post(mfe, mask, 2),
            "packed_boxes": lambda: post(mfe, bits, 3),
            "base_morph": lambda: motion.morph(ma | mb, 3, 1, 3),
            "packed_morph": lambda: packed(pack(ma | mb)),
            "separate_median_pack": lambda: pack(motion.mask(*a, cfg) | motion.mask(*b, cfg)),
            "dual_median_pack": dual,
        }
        for name, run in graphs.items():
            tasks[name] = lambda run=run: [run(t, s) for t, s in inputs]
        events = {k: measure(tasks[k]) for k in (reversed(tasks) if i%2 else tasks)}
        torch.cuda.current_stream().synchronize()
        if i >= 14:
            for name, (begin, end) in events.items():
                times.setdefault(name, []).append(begin.elapsed_time(end))
        frames.pop(0)
    cap.release()
    return {k: [float(np.mean(v)), float(np.percentile(v, 95))] for k, v in times.items()}


if __name__ == "__main__":
    torch.cuda.set_stream(torch.cuda.Stream())
    exp.load_solver()
    mfe = CudaMfe(cfg, 3840, 2160, warp_backend="opencv",
                  gray_library=str(ROOT / "project/lib/mgmd-mfe-gray.so"),
                  warp_diff_library=library, morphology_library=library)
    mfe.resident_regions = ops, 3072
    mfe.buf_ccl = BufCcl(str(ROOT / "project/lib/mgmd-buf-ccl.so"), 3840, 2160,
                         torch.cuda.current_stream())
    graphs = {"base_fit": mfe._capture_homography()}
    for name, custom in (("score_fit", False), ("solve_fit", True)):
        mfe._homography = lambda t, s: exp.homography(mfe, t, s, custom)
        graphs[name] = mfe._capture_homography()
    print(json.dumps({c: profile(c, graphs, mfe) for c in ("08", "30", "58", "63", "70")}, indent=2))
