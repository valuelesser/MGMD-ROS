"""Full-timeline, unpaced, paired validation. Each invocation uses one resolution."""
import argparse
import csv
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from verify import (CudaPipeline, CudaTf, BufCcl, OpenCvCudaDecoder, ResidentOps, Engine,
                    DeviceConfirmation, reference, configure_replay, parse_xml,
                    Detection, evaluate, IOU, metrics)
from scripts.experiments.lad_tensorrt.score_lad_trt import targets_at, match
# The legacy scoring scripts use sibling imports and prepend their folder
# to sys.path. Keep the runtime with the compiled crop library first.
sys.path.append(str(Path(__file__).resolve().parents[1]/"lad_tensorrt"))
from score_multi import FRAMES
from mgmd.metrics import EvalResult


def clips(hd):
    if hd:
        path = Path(__file__).resolve().parents[1]/"hd_native/manifest.tsv"
        for line in path.read_text().splitlines():
            name, _, skip, n = line.split()
            yield name, f"/data/videos/{name}.mp4", int(skip), int(n)
    else:
        for key, n in FRAMES.items():
            yield "phantom"+key, f"/tmp/mgmd-ard-30-phantom{key}.mp4", 0, n
        yield "cam3", os.getenv("MGMD_CAM3_VIDEO", "/tmp/mgmd-cam3-20261130.mp4"), 0, 10933


def score(name, hd, n, outputs):
    gt = Path("/data/annotations")/name
    if hd:
        truth = {i: parse_xml(gt/f"{name}_{i:04d}.xml") for i in range(1, n+1)}
        return {k: metrics(evaluate({i: [Detection(*b) for b in boxes]
                                     for i, boxes in rows.items()}, truth, IOU))
                for k, rows in outputs.items()}
    if name == "cam3":
        path = Path(os.getenv("MGMD_CAM3_GT", "/workspace/MGMD-ROS/tracking/data_derived/gt/D4_cam3.csv"))
        with path.open() as source:
            records = list(csv.DictReader(source))
        assert [int(r["frame"]) for r in records] == list(range(n))
        truth = {i+1: (float(r["cx"]), float(r["cy"])) for i,r in enumerate(records[1:-1],1)
                 if r["visible"] == "1" and r["out_of_frame"] == "0"}
        total = len(truth)

        def hits(rows):
            return sum(any(math.hypot((a+c)/2-x, (b+d)/2-y) <= 20 for a,b,c,d in rows[i])
                       for i,(x,y) in truth.items())
    else:
        truth = {i: targets_at(gt/f"{name}_{i:04d}.xml") for i in range(2,n)}
        total = sum(map(len, truth.values()))

        def hits(rows):
            return sum(match(t, rows[i]) for i,t in truth.items())
    results = {}
    for k, rows in outputs.items():
        tp = hits(rows)
        results[k] = metrics(EvalResult(iou_thresh=.5, tp=tp,
                                       fp=sum(map(len, rows.values()))-tp, fn=total-tp))
    return results


@torch.inference_mode()
def run(runtime, work, hd, names, pair_fp32=False):
    width, height = (1920, 1080) if hd else (3840, 2160)
    lib = runtime/"project/lib"
    ops = ResidentOps(str(lib/"mgmd-all-in-gpu.so"), True)
    configure_replay("trt", "tf", 15 if hd else 60)
    stream = torch.cuda.current_stream()
    tracker = CudaTf(runtime/"sparse.so", track_capacity=12288, det_capacity=3072)
    pipe = CudaPipeline(None, width, height, warp_backend="opencv", mfe_stream=stream, model_stream=stream,
                        tracker=tracker, async_lad=True, resident_ops=ops, ransac_graph=True,
                        gray_library=str(lib/"mgmd-mfe-gray.so"), morphology_library=str(lib/"mgmd-mfe-motion.so"),
                        warp_diff_library=str(lib/"mgmd-mfe-motion.so"), lad_batch=True, lad_graph=True)
    pipe.mfe.resident_regions = ops, tracker.det_capacity
    pipe.mfe.buf_ccl = BufCcl(str(lib/"mgmd-buf-ccl.so"), width, height, stream)
    engine = Engine(work/"engine.so", ops, height, width)
    if pair_fp32 and engine.precision != "fp16":
        raise ValueError("Use fp16 for the paired comparison")
    fp32 = Engine(work/"engine.so", ops, height, width, precision="fp32") if pair_fp32 else None
    for name, video, skip, n in clips(hd):
        if names and name not in names:
            continue
        label = f"{height}p-{name}"
        print("START", label, n, flush=True)
        baseline_key = "fp32" if fp32 else "trt"
        outputs = {"custom": {}, baseline_key: {}}
        if fp32:
            fp32.prev.zero_()
        baseline_times = []
        tracker.reset()
        pipe.mfe.clear_gray_cache()
        engine.prev.zero_()
        state = DeviceConfirmation(3)
        window = deque(maxlen=3)
        peak = extra = reused = different = 0
        elapsed = []
        begin = time.perf_counter()
        with OpenCvCudaDecoder(video, skip, True) as decoder:
            for i in range(n):
                frame = decoder.read()
                assert frame is not None and frame.seq == i, (name, i)
                stream.wait_event(frame.ready)
                window.append(frame)
                if i < 2:
                    continue
                center = window[1]
                gray = pipe.mfe.gray_frames(tuple(f.image for f in window), tuple(f.seq for f in window))
                boxes, scores, count = pipe.mfe.candidates_from_gray(gray, lambda _: None)
                tf = tracker.step(boxes, scores, center.seq, count)
                start = stream.record_event(torch.cuda.Event(enable_timing=True))
                packet = engine.step(center.image, tf, center.seq)
                stop = stream.record_event(torch.cuda.Event(enable_timing=True))
                packet = packet.cpu().numpy()
                rows, fresh, active, reuse, status = map(int, packet[0, 1:6])
                assert not status, (label, i, status)
                elapsed.append(start.elapsed_time(stop))
                got = packet[1:rows+1,:6]
                if fp32:
                    first = stream.record_event(torch.cuda.Event(enable_timing=True))
                    other = fp32.step(center.image, tf, center.seq)
                    last = stream.record_event(torch.cuda.Event(enable_timing=True))
                    other = other.cpu().numpy()
                    assert other[0,5] == 0 and other[0,0] == packet[0,0] == center.seq
                    baseline = other[1:1+int(other[0,1]), :6]
                    baseline_times.append(first.elapsed_time(last))
                else:
                    _, baseline = reference(pipe, state, center.image, tf, center.seq)
                different += int(not np.array_equal(got[:,[0,1,2,3,5]], baseline[:,[0,1,2,3,5]]))
                outputs["custom"][i] = got[:,:4].tolist()
                outputs[baseline_key][i] = baseline[:,:4].tolist()
                peak = max(peak, active)
                extra += int(active > engine.slots)
                reused += reuse
                if i % 500 == 0:
                    print(label, i, round(time.perf_counter()-begin, 1), flush=True)
        assert len(elapsed) == n-2
        result = dict(clip=name, height=height, windows=n-2, slots=engine.slots, lad_precision=engine.precision,
                      max_lad=peak, multi_batch_windows=extra, reused=reused,
                      xyxy_or_id_differences=different, mean_ms=float(np.mean(elapsed[2:])),
                      p95_ms=float(np.percentile(elapsed[2:],95)), scores=score(name, hd, n, outputs))
        if fp32:
            result["fp32_mean_ms"] = float(np.mean(baseline_times[2:]))
            result["fp32_p95_ms"] = float(np.percentile(baseline_times[2:],95))
            label += "-mixed-vs-fp32"
        (work/(label+".json")).write_text(json.dumps(result, indent=2)+"\n")
        print("FINISH", label, round(time.perf_counter()-begin,1), result["scores"], flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("runtime", type=Path)
    args.add_argument("work", type=Path)
    args.add_argument("resolution", choices=["hd", "4k"])
    args.add_argument("names", nargs="*")
    args.add_argument("--pair-fp32", action="store_true")
    options = args.parse_args()
    hd = options.resolution == "hd"
    if not __debug__ or set(options.names)-{row[0] for row in clips(hd)}:
        args.error("Unknown clip or disabled assertions")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(options.runtime, options.work, hd, options.names, options.pair_fp32)
