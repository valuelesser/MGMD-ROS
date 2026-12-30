"""Paired, unpaced NVDEC replay. CPU reads for the oracle are outside Engine.step."""
import argparse
import ctypes as C
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from engine import Engine
from mgmd.annotations import parse_xml
from mgmd.metrics import Detection, EvalResult, evaluate
from scripts.experiments.lad_tensorrt.score_lad_trt import targets_at, match
from mgmd_onnx.cuda_buf_ccl import BufCcl
from mgmd_onnx.cuda_opencv_decoder import OpenCvCudaDecoder
from mgmd_onnx.cuda_pipeline import CudaPipeline
from mgmd_onnx.cuda_tf import CudaTf
from mgmd_onnx.device_confirmation import DeviceConfirmation
from mgmd_onnx.resident_ops import ResidentOps
from scripts.experiments.lad_tensorrt.bench_lad_trt import configure_replay
from scripts.experiments.hd_native.score import IOU, metrics


def reference(pipe, state, image, tf, seq):
    n = int(tf.count)
    tracks, ids = tf.boxes[:n], tf.ids[:n]
    reuse = torch.zeros(n, device="cuda", dtype=torch.bool)
    scores = tracks.new_zeros(n)
    if n and state.snapshot is not None:
        reuse, scores, _ = state.match(state.snapshot, ids)
    reused = torch.column_stack((tracks[reuse], scores[reuse], ids[reuse]))
    fresh, fresh_ids, _ = pipe.select_lac(image, tracks[~reuse], ids[~reuse])
    found = pipe.refine_tracks(image, fresh, fresh_ids)
    rows = torch.cat((found, reused))
    state.observe(seq, rows, len(reused))
    return [n-len(reused), len(fresh), len(reused)], rows


def transitions(engine, image, box):
    # Repeat a real accepted track with independent IDs. Exercise the same captured graph.
    limit = 4
    tf = SimpleNamespace(boxes=box.repeat(engine.capacity, 1),
                         ids=torch.arange(10, 10+engine.capacity, device="cuda"),
                         count=torch.zeros(1, device="cuda", dtype=torch.int32),
                         status=torch.zeros(1, device="cuda", dtype=torch.int32))

    def check(seq, n, expected):
        tf.count.fill_(n)
        packet = engine.step(image, tf, seq).cpu().numpy()
        assert list(packet[0, 1:6]) == expected, (seq, packet[0], expected)
        if not expected[-1]:
            _, fresh, active, _, _ = expected
            assert engine.state[6:].tolist() == [(fresh+63)//64] + [
                int(active%4 == k) for k in (1, 2, 3)] + [active//4]
        return packet

    engine.prev.zero_()
    check(0, 0, [0,0,0,0,0])
    for seq in (1,2,4,5,6):
        check(seq, 1, [1,1,1,0,0])
    check(7, 1, [1,0,0,1,0])
    mixed = check(8, 2, [2,1,1,1,0])
    assert list(mixed[1:3,5]) == [11,10]
    multi = check(9, limit+2, [limit+2,limit+1,limit+1,1,0])
    assert list(multi[1:limit+3,5]) == list(range(11,11+limit+1))+[10]
    check(10, 0, [0,0,0,0,0])
    n = 129
    many = check(11, n, [n,n,n,0,0])
    assert list(many[1:n+1,5]) == list(range(10,10+n))
    # The final single ROI uses a different TensorRT plan from the 32 full batches.
    assert np.all(many[1:n,:5] == many[1,:5])
    assert np.array_equal(many[n,:5], mixed[1,:5])
    assert np.array_equal(many[1:5,:5], multi[1:5,:5])
    previous = engine.prev.clone()
    check(12, engine.capacity+1, [0,0,0,0,3])
    assert torch.equal(previous, engine.prev)
    tf.status.fill_(2)
    check(13, 1, [0,0,0,0,2])
    assert torch.equal(previous, engine.prev)
    tf.status.zero_()
    for n in (2, 3, 4, 5, 6, 7, 8):
        engine.prev.zero_()
        check(14+n, n, [n,n,n,0,0])


def check_partial_models(library, pipe, image, box):
    # Repeat one known positive through consecutive windows. In partial modes
    # confirmation must never replace new inferences with cached detections.
    tf = SimpleNamespace(boxes=box.repeat(Engine.capacity, 1),
                         ids=torch.arange(10, 10+Engine.capacity, device="cuda"),
                         count=torch.zeros(1, device="cuda", dtype=torch.int32),
                         status=torch.zeros(1, device="cuda", dtype=torch.int32))
    for lac, lad in ((False, False), (True, False), (False, True)):
        config = SimpleNamespace(**vars(pipe))
        config.lac = pipe.lac if lac else None
        config.lad = pipe.lad if lad else None
        engine = Engine(library, config)
        try:
            n = 5 if lad else 65
            boxes, ids = tf.boxes[:n], tf.ids[:n]
            if lad:
                expected = pipe.refine_tracks(image, boxes, ids)
            else:
                scores = pipe._classify(image, boxes) if lac else boxes.new_zeros(n)
                expected = torch.column_stack((boxes, scores, ids))
            assert len(expected) == n
            tf.count.fill_(n)
            for seq in range(4):
                packet = engine.step(image, tf, seq)
                assert packet[0, 1:6].tolist() == [n, n, n, 0, 0]
                assert engine.state[6:].tolist() == [2*lac, int(lad), 0, 0, int(lad)]
                torch.testing.assert_close(packet[1:n+1, :6], expected.double(), atol=1e-12, rtol=0)
            tf.count.zero_()
            assert engine.step(image, tf, 4)[0, 1:6].tolist() == [0]*5
            assert engine.state[6:].tolist() == [0]*5
        finally:
            engine.close()


def score(name, hd, n, outputs):
    gt = Path("/data/annotations")/name
    if hd:
        truth = {i: parse_xml(gt/f"{name}_{i:04d}.xml") for i in range(1, n+1)}
        return {k: metrics(evaluate({i: [Detection(*b) for b in boxes]
                                     for i, boxes in rows.items()}, truth, IOU))
                for k, rows in outputs.items()}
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
def run(runtime, work, hd, windows):
    scope = C.CDLL(None).audit_copy_scope
    scope.argtypes = [C.c_char_p]
    scope.restype = None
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
    engine = Engine(work/"graph.so", pipe)
    scope(b"control")
    engine.state.cpu()
    scope(None)
    if hd:
        name, video, skip, n = "phantom30", "/data/videos/phantom30.mp4", 25, 1498
    else:
        name, video, skip, n = "phantom08", "/tmp/mgmd-ard-30-phantom08.mp4", 0, 1501
    frames = min(windows+2, n) if windows else n
    state = DeviceConfirmation(3)
    window = deque(maxlen=3)
    sample = None
    elapsed = {"conditional": [], "baseline": []}
    outputs = {k: {} for k in elapsed}
    failures = []
    peak = reused = lad = fresh_total = empty = multi = 0
    peak_fresh = 0
    max_score = 0.
    with OpenCvCudaDecoder(video, skip, True) as decoder:
        for i in range(frames):
            frame = decoder.read()
            assert frame is not None and frame.seq == i
            stream.wait_event(frame.ready)
            window.append(frame)
            if i < 2:
                continue
            center = window[1]
            seq = center.seq
            gray = pipe.mfe.gray_frames(tuple(f.image for f in window), tuple(f.seq for f in window))
            boxes, scores, count = pipe.mfe.candidates_from_gray(gray, lambda _: None)
            tf = tracker.step(boxes, scores, seq, count)
            start = stream.record_event(torch.cuda.Event(enable_timing=True))
            scope(b"conditional")
            try:
                packet = engine.step(center.image, tf, seq)
            finally:
                scope(None)
            end = stream.record_event(torch.cuda.Event(enable_timing=True))
            result = packet.cpu().numpy()
            n, fresh, active, reuse, status = map(int, result[0, 1:6])
            assert not status and result[0,0] == seq and 0 <= reuse <= n <= engine.capacity, result[0]
            got = result[1:n+1,:6]
            assert np.isfinite(got).all()
            first = stream.record_event(torch.cuda.Event(enable_timing=True))
            counts, expected = reference(pipe, state, center.image, tf, seq)
            last = stream.record_event(torch.cuda.Event(enable_timing=True))
            expected = expected.cpu().numpy()
            last.synchronize()
            if seq > 12:
                elapsed["conditional"].append(start.elapsed_time(end))
                elapsed["baseline"].append(first.elapsed_time(last))
            if counts != [fresh, active, reuse] or not np.array_equal(
                    got[:,[0,1,2,3,5]], expected[:,[0,1,2,3,5]]):
                failures.append((seq, counts, [fresh, active, reuse]))
            elif n:
                max_score = max(max_score, float(abs(got[:,4]-expected[:,4]).max()))
            outputs["conditional"][seq+1] = got[:,:4].tolist()
            outputs["baseline"][seq+1] = expected[:,:4].tolist()
            if sample is None and n > reuse:
                valid = fresh + reuse
                box = tf.boxes[:valid][tf.ids[:valid] == int(got[0,5])]
                assert len(box) == 1
                sample = center.image.clone(), box.clone()
            peak = max(peak, active)
            peak_fresh = max(peak_fresh, fresh)
            fresh_total += fresh
            empty += int(fresh == 0)
            multi += int(active > 4)
            reused += reuse
            lad += active
            if i % 500 == 0:
                print(name, i, len(failures), flush=True)
    if sample:
        transitions(engine, *sample)
    engine.close()
    if sample:
        check_partial_models(work/"graph.so", pipe, *sample)
    log = (work/f"{name}.log").read_text().splitlines()
    assert any("control async kind=2" in line for line in log)
    trace = [line for line in log if line.startswith("conditional ")]
    unexpected = [line for line in trace if "async kind=3" not in line]
    assert len(trace) >= 4*(frames-2) and not unexpected, (len(trace), unexpected[:10])
    result = dict(clip=name, windows=frames-2, fresh=fresh_total, max_fresh=peak_fresh,
                  no_fresh=empty, max_lad=peak, multi_batch=multi, reused=reused, lad=lad,
                  count_box_id_differences=len(failures), first=failures[:5], max_score_error=max_score,
                  transitions=sample is not None, partial_models=sample is not None,
                  d2d_calls=len(trace), observed_d2h_or_wait=len(unexpected),
                  event_ms={k: dict(mean=float(np.mean(t)), p95=float(np.percentile(t,95)))
                            for k,t in elapsed.items() if t})
    if not windows:
        assert sample is not None
        result["scores"] = score(name, hd, frames, outputs)
    print(result)
    (work/f"{name}.json").write_text(json.dumps(result, indent=2)+"\n")
    assert not failures and max_score == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("clip", choices=["phantom30", "phantom08"])
    parser.add_argument("--windows", type=int)
    args = parser.parse_args()
    if args.windows is not None and args.windows < 1:
        parser.error("--windows must be positive")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.runtime, args.work, args.clip == "phantom30", args.windows)
