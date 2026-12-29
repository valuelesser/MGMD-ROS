"""Compare custom CUDA and deployed TensorRT on identical NVDEC/MFE/TF outputs."""
import argparse
import ctypes as C
import json
from collections import deque
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort
import torch

from engine import Engine
from mgmd import config
from mgmd.annotations import parse_xml
from mgmd.metrics import Detection, evaluate
from mgmd_onnx.cuda_buf_ccl import BufCcl
from mgmd_onnx.cuda_opencv_decoder import OpenCvCudaDecoder
from mgmd_onnx.cuda_pipeline import CudaPipeline
from mgmd_onnx.cuda_tf import CudaTf
from mgmd_onnx.device_confirmation import DeviceConfirmation
from mgmd_onnx.resident_ops import ResidentOps
from scripts.experiments.lad_tensorrt.bench_lad_trt import configure_replay
from scripts.experiments.hd_native.score import IOU, metrics


def reference(pipe, state, image, tf, seq, diagnostic=None):
    n = int(tf.count)
    tracks, ids = tf.boxes[:n], tf.ids[:n]
    reuse = torch.zeros(n, device="cuda", dtype=torch.bool)
    scores = tracks.new_zeros(n)
    if n and state.snapshot is not None:
        reuse, scores, _ = state.match(state.snapshot, ids)
    reused = torch.column_stack((tracks[reuse], scores[reuse], ids[reuse]))
    fresh, fresh_ids, _ = pipe.select_lac(image, tracks[~reuse], ids[~reuse])
    if diagnostic is not None and len(fresh) != diagnostic["active"]:
        engine = diagnostic["engine"]
        x, keys = tracks[~reuse], ids[~reuse]
        if len(keys) == diagnostic["fresh"] and torch.equal(keys, engine.buffers[1][:len(keys),5].long()):
            # Pin the pixels: compare all backends on the exact same 32x32 crops.
            crops = engine.crops[:len(keys)].view(-1, 3, 32, 32)
            custom = engine.logits[:len(keys)].double().softmax(1)[:,1]
            trt = pipe.lac.run(crops)[0].double().softmax(1)[:,1]
            assert torch.equal(trt, pipe._classify(image, x))
            session = oracle("lac")
            logits = session.run(None, {session.get_inputs()[0].name: crops.cpu().numpy()})[0]
            fp32 = torch.from_numpy(logits).double().softmax(1)[:,1]
            for j in ((custom >= .5) != (trt >= .5)).nonzero().flatten().tolist():
                diagnostic["rows"].append(dict(frame=seq+1, track=int(keys[j]), box=x[j].tolist(),
                                               custom=float(custom[j]), trt=float(trt[j]), ort=float(fp32[j])))
    found = pipe.refine_tracks(image, fresh, fresh_ids)
    rows = torch.cat((found, reused))
    state.observe(seq, rows, len(reused))
    return [n-len(reused), len(fresh), len(reused)], rows.cpu().numpy()


@lru_cache(None)
def oracle(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(config.WEIGHTS_DIR/(name+".onnx")),
                                options, providers=["CPUExecutionProvider"])


def numeric(engine, fresh, active, errors):
    # Recheck all network inputs of the first positive batch and divergent
    # windows against an independent FP32 backend, outside the timed path.
    if fresh:
        session = oracle("lac")
        crops = engine.crops[:fresh].view(fresh, 3, 32, 32).cpu().numpy()
        expected = session.run(None, {session.get_inputs()[0].name: crops})[0]
        actual = engine.logits[:fresh].cpu().numpy()
        delta = abs(actual-expected)
        errors["logit"] = max(errors["logit"], float(delta.max()))
        errors["lac_rows"] += fresh
        assert np.array_equal(expected[:,1] >= expected[:,0], actual[:,1] >= actual[:,0])
    # The scratch slab retains the final batch after device-side relaunch.
    for i in range((active-1) % engine.slots + 1 if active else 0):
        session = oracle("yolov5s_GLAD-crop")
        crop = engine.images[i:i+1].cpu().numpy()
        expected = session.run(None, {session.get_inputs()[0].name: crop})[0]
        delta = abs(engine.raw[i].cpu().numpy()-expected[0])
        assert np.isfinite(delta).all()
        errors["xywh"] = max(errors["xywh"], float(delta[:,:4].max()))
        errors["probability"] = max(errors["probability"], float(delta[:,4:].max()))
        errors["lad_rows"] += 1
    assert errors["logit"] < 1e-4, errors
    if engine.precision == "fp32":
        assert errors["xywh"] < .05 and errors["probability"] < 1e-4, errors


def transitions(engine, image, box):
    # Repeat a real accepted track with independent IDs. Exercise the same captured graph.
    limit = engine.slots
    tf = SimpleNamespace(boxes=box.repeat(engine.capacity, 1),
                         ids=torch.arange(10, 10+engine.capacity, device="cuda"),
                         count=torch.zeros(1, device="cuda", dtype=torch.int32),
                         status=torch.zeros(1, device="cuda", dtype=torch.int32))

    def check(seq, n, expected):
        tf.count.fill_(n)
        packet = engine.step(image, tf, seq).cpu().numpy()
        assert list(packet[0, 1:6]) == expected, (seq, packet[0], expected)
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
    n = 25
    many = check(11, n, [n,n,n,0,0])
    assert list(many[1:n+1,5]) == list(range(10,10+n))
    assert np.all(many[1:n+1,:5] == many[1,:5])
    previous = engine.prev.clone()
    check(12, engine.capacity+1, [0,0,0,0,3])
    assert torch.equal(previous, engine.prev)
    tf.status.fill_(2)
    check(13, 1, [0,0,0,0,2])
    assert torch.equal(previous, engine.prev)


@torch.inference_mode()
def verify(runtime, work, windows):
    scope = C.CDLL(None).audit_copy_scope
    scope.argtypes = [C.c_char_p]
    scope.restype = None
    lib = runtime/"project/lib"
    ops = ResidentOps(str(lib/"mgmd-all-in-gpu.so"), True)
    configure_replay("trt", "tf", 15)
    stream = torch.cuda.current_stream()
    tracker = CudaTf(runtime/"sparse.so", track_capacity=12288, det_capacity=3072)
    pipe = CudaPipeline(None, 1920, 1080, warp_backend="opencv", mfe_stream=stream, model_stream=stream,
                        tracker=tracker, async_lad=True, resident_ops=ops, ransac_graph=True,
                        gray_library=str(lib/"mgmd-mfe-gray.so"), morphology_library=str(lib/"mgmd-mfe-motion.so"),
                        warp_diff_library=str(lib/"mgmd-mfe-motion.so"), lad_batch=True, lad_graph=True)
    pipe.mfe.resident_regions = ops, tracker.det_capacity
    pipe.mfe.buf_ccl = BufCcl(str(lib/"mgmd-buf-ccl.so"), 1920, 1080, stream)
    state = DeviceConfirmation(3)
    engine = Engine(work/"engine.so", ops, 1080, 1920)
    window = deque(maxlen=3)
    durations, failures = [], []
    errors = dict(logit=0., xywh=0., probability=0., lac_rows=0, lad_rows=0)
    # Positive control: ensure LD_PRELOAD actually observes a known D2H.
    scope(b"control")
    engine.counts.cpu()
    scope(None)
    max_score_error = max_coord_error = 0.
    count_changes = id_changes = coord_changes = 0
    predictions = {"custom": {}, "trt": {}}
    boundaries = []
    tracks = detections = reused = lad = peak = 0
    sample = None
    with OpenCvCudaDecoder("/data/videos/phantom30.mp4", 25, True) as decoder:
        for i in range(windows+2):
            frame = decoder.read()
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
            scope(b"custom")
            try:
                packet = engine.step(center.image, tf, seq)
            finally:
                scope(None)
            end = stream.record_event(torch.cuda.Event(enable_timing=True))
            result = packet.cpu().numpy()
            n, fresh, active, reuse, status = map(int, result[0, 1:6])
            assert not status, (seq, status, active)
            got = result[1:n+1,:6]
            if seq > 2:
                durations.append([active, start.elapsed_time(end)])
            counts, expected = reference(pipe, state, center.image, tf, seq,
                                         dict(active=active, fresh=fresh, engine=engine, rows=boundaries))
            for name, rows in (("custom", got), ("trt", expected)):
                predictions[name][seq+1] = [Detection(*row[:4].tolist()) for row in rows]
            same_ids = np.array_equal(got[:,5], expected[:,5])
            changed = [fresh,active,reuse] != counts
            count_changes += int(changed)
            id_changes += int(not same_ids)
            displacement = 0.
            if same_ids and n:
                displacement = float(abs(got[:,:4]-expected[:,:4]).max())
                max_coord_error = max(max_coord_error, displacement)
                max_score_error = max(max_score_error, float(abs(got[:,4]-expected[:,4]).max()))
                coord_changes += int(displacement > 0)
            if (active and not errors["lad_rows"]) or changed or not same_ids or displacement:
                numeric(engine, fresh, active, errors)
            if changed or not same_ids or displacement:
                failures.append(dict(seq=seq, custom=[fresh,active,reuse], trt=counts,
                                     rows=[n,len(expected)], same_ids=same_ids, max_px=displacement))
            if sample is None and n > reuse:
                valid = fresh + reuse
                box = tf.boxes[:valid][tf.ids[:valid] == int(got[0,5])]
                assert len(box) == 1
                sample = center.image.clone(), box.clone()
            tracks += fresh+reuse
            detections += n
            reused += reuse
            lad += active
            peak = max(peak, active)
    assert sample and errors["lad_rows"], "Need a longer run with a positive detection"
    transitions(engine, *sample)
    log = (work/"trace.log").read_text().splitlines()
    assert any(line.startswith("control ") and "kind=2 " in line for line in log)
    lines = [line for line in log if line.startswith("custom ")]
    calls = [line for line in lines if "kind=3 " not in line]
    assert not calls, calls[:5]
    timing = {}
    for name, times in (("all", [t for n,t in durations]), ("empty", [t for n,t in durations if not n]),
                        ("active", [t for n,t in durations if n])):
        if times:
            timing[name] = dict(windows=len(times), mean_ms=float(np.mean(times)), p95_ms=float(np.percentile(times,95)))
    truth = {i: parse_xml(Path(f"/data/annotations/phantom30/phantom30_{i:04d}.xml"))
             for i in range(1, windows+3)}
    scores = {name: metrics(evaluate(rows, truth, IOU)) for name, rows in predictions.items()}
    return dict(video="phantom30", lad_precision=engine.precision, windows=windows, tracks=tracks, detections=detections, reused=reused,
                lad_crops=lad, max_lad=peak, slots=engine.slots, fp32_check=errors,
                trt_mismatch_windows=len(failures), mismatches=failures, independent_state=True,
                lac_boundaries=boundaries,
                count_changes=count_changes, id_changes=id_changes, coord_changes_same_ids=coord_changes,
                max_score_delta_same_ids=max_score_error, max_px_same_ids=max_coord_error,
                iou=IOU, full_timeline=scores, transitions="passed",
                d2h_control="passed", intercepted_d2d=len(lines), intercepted_other=len(calls), step_timing=timing,
                gpu=torch.cuda.get_device_name(), torch_version=torch.__version__)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("runtime", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--windows", type=int, default=64, choices=range(3,1497), metavar="N")
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = verify(args.runtime, args.work, args.windows)
    (args.work/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
