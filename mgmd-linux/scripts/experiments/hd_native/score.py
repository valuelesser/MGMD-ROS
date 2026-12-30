#!/usr/bin/env python3
"""Score the fixed ARD-MAV 1080p test set using its full annotated timeline."""
import argparse
import json
import math
from pathlib import Path
import re

from mgmd.annotations import parse_xml
from mgmd.config import TEST_IDS, video_id_to_name
from mgmd.metrics import Detection, EvalResult, evaluate

IOU = 0.25
RESOLUTION = [1920, 1080]


def metrics(result):
    return {key: getattr(result, key) for key in ("tp", "fp", "fn", "precision", "recall", "f1")}


def score(annotations, logs, clip, rate, leading, frame_count, profile="baseline"):
    stem = logs / clip
    log = stem.with_suffix(".log").read_text()
    assert "process has finished cleanly" in log and "Traceback" not in log, stem
    mode_markers = {
        "baseline": ("Replay variant=base", "batch=False graph=True", "backend=ort"),
        "optimized": ("Replay variant=tf", "MFE experiment=score", "batch=True graph=True",
                      "LAC TensorRT", "LAD TensorRT", "backend=trt"),
    }
    for marker in ("1 detection lane(s)", "NVDEC", f"HD detection profile={profile}",
                   "candidate_min_area=15", *mode_markers[profile]):
        assert marker in log, (stem, marker)
    counts = re.search(r"GPU summary: read=(\d+) processed=(\d+) skipped=(\d+) "
                       r"detection_frames=(\d+) wall=([\d.]+)s", log)
    read, processed, skipped, detected = map(int, counts.groups()[:4])
    seconds = float(counts[5])
    assert read == frame_count and processed + skipped == read - 2, stem
    rows = json.loads(stem.with_suffix(".json").read_text())
    ids = [seq for seq, *_ in rows]
    assert len(ids) == processed and ids == sorted(set(ids)), stem
    assert all(2 <= seq < read for seq in ids), stem
    assert all(row[1:3] == RESOLUTION for row in rows), stem
    assert sum(bool(row[3]) for row in rows) == detected, stem

    truth = {i: parse_xml(annotations / clip / f"{clip}_{i:04d}.xml")
             for i in range(1, frame_count + 1)}
    detections = {seq: [Detection(*box) for box in boxes] for seq, _, _, boxes in rows}
    full = evaluate(detections, truth, IOU)
    considered = evaluate(detections, {seq: truth[seq] for seq in ids}, IOU)
    preview = json.loads(stem.with_name(stem.name + "-summary.json").read_text())
    assert preview["encoded_size"] == preview["displayed_size"] == RESOLUTION, stem
    # Inverting a PTS interval can differ from the manifest ratio by a few ulps.
    assert math.isclose(preview["source_fps"], rate, rel_tol=0, abs_tol=1e-10), stem
    assert preview["source_frames"] == read, stem
    assert preview["detector_windows"] == processed and preview["detector_skipped"] == skipped, stem
    assert preview["frames_encoded"] + preview["preview_waiting_replaced"] == read - 2, stem
    latency = json.loads(log.split("GPU frame latency (ms): ")[1].splitlines()[0])
    return dict(source_fps=rate, decoder_leading_frames=leading, source_frames=read, center_windows=read - 2,
                processed=processed, skipped=skipped, seconds=seconds, detection_fps=processed / seconds,
                source_to_detection_ms=latency["source_to_detection"],
                full_timeline=metrics(full), processed_only=metrics(considered), preview=preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.tsv"))
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--videos", nargs="+", choices=[video_id_to_name(i) for i in TEST_IDS])
    args = parser.parse_args()
    profile = "baseline" if args.baseline else "optimized"
    logs = args.runtime / ("logs-baseline" if args.baseline else "logs")
    runs = {}
    for line in args.manifest.read_text().splitlines():
        clip, rate, leading, length = line.split()
        if not args.videos or clip in args.videos:
            runs[clip] = score(args.annotations, logs, clip, float(rate), int(leading), int(length), profile)
    assert list(runs) == [video_id_to_name(i) for i in TEST_IDS
                          if not args.videos or video_id_to_name(i) in args.videos]
    total = {key: sum(row[key] for row in runs.values())
             for key in ("source_frames", "center_windows", "processed", "skipped", "seconds")}
    if not args.videos:
        assert total["source_frames"] == 28337
    total["detection_fps"] = total["processed"] / total["seconds"]
    total["coverage"] = total["processed"] / total["center_windows"]
    for scope in ("full_timeline", "processed_only"):
        counts = {key: sum(row[scope][key] for row in runs.values()) for key in ("tp", "fp", "fn")}
        total[scope] = metrics(EvalResult(iou_thresh=IOU, **counts))
    total["gt_objects"] = total["full_timeline"]["tp"] + total["full_timeline"]["fn"]
    for key in ("frames_encoded", "frames_decoded", "frames_painted", "preview_waiting_replaced"):
        total[key] = sum(row["preview"][key] for row in runs.values())
    total["painted_per_detector_wall_second"] = total["frames_painted"] / total["seconds"]
    print(json.dumps(dict(profile=profile, resolution=RESOLUTION, iou=IOU, total=total, clips=runs), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
