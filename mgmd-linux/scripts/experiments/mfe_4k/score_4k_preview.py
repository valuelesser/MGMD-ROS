#!/usr/bin/env python3
"""Score the 4K real-time replay using ARD-MAV XML and source frame IDs."""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lad_tensorrt"))
from score_lad_trt import match, targets_at
from score_multi import FRAMES


def metrics(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else 0,
                recall=tp / (tp + fn) if tp + fn else 0,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)


def read_replay(log_dir, name, frame_count):
    stem = log_dir / f"{name}-live"
    log = stem.with_suffix(".log").read_text()
    assert "Traceback" not in log and "process has finished cleanly" in log, stem
    mixed = "Custom CUDA FP16/FP32:" in log
    custom = mixed or "Custom CUDA FP32" in log
    markers = ("NVDEC", "batch=False graph=False") if custom else ("Replay variant=tf", "LAC TensorRT")
    for marker in ("MFE experiment=score", "candidate_min_area=60", *markers):
        assert marker in log, (stem, marker)
    counts = re.search(r"GPU summary: read=(\d+) processed=(\d+) skipped=(\d+) "
                       r"detection_frames=(\d+) wall=([\d.]+)s", log)
    read, processed, skipped, nonempty = map(int, counts.groups()[:4])
    seconds = float(counts[5])
    assert read == frame_count and processed + skipped == read - 2
    rows = json.loads(stem.with_suffix(".json").read_text())
    ids = [r[0] for r in rows]
    assert len(ids) == processed and ids == sorted(set(ids)) and all(2 <= seq < read for seq in ids)
    assert sum(bool(row[3]) for row in rows) == nonempty
    assert all(row[1:3] == [3840, 2160] for row in rows)
    preview = json.loads(stem.with_name(stem.name + "-summary.json").read_text())
    assert preview["detector_windows"] == processed and preview["detector_skipped"] == skipped
    assert preview["frames_encoded"] + preview["preview_waiting_replaced"] == processed + skipped
    latency = json.loads(log.split("GPU frame latency (ms): ")[1].splitlines()[0])
    replay = dict(profile="custom_fp16" if mixed else "custom" if custom else "tensorrt",
                  source_frames=read, center_windows=read - 2, processed=processed, skipped=skipped,
                seconds=seconds, detection_fps=processed / seconds,
                source_to_detection_ms=latency["source_to_detection"],
                preview={key: preview[key] for key in (
                    "frames_encoded", "frames_decoded", "frames_painted", "preview_waiting_replaced",
                    "encode_fps", "paint_fps", "source_to_encoded_ms", "source_to_paint_ms",
                    "receive_to_paint_ms", "paint_after_detection_s")})
    return replay, rows


def score(log_dir, annotations, clip):
    name = "phantom" + clip
    replay, rows = read_replay(log_dir, name, FRAMES[clip])
    gt = {i: targets_at(annotations / name / f"{name}_{i:04d}.xml")
          for i in range(2, replay["source_frames"])}
    tp = sum(match(gt[seq], boxes) for seq, _, _, boxes in rows)
    fp = sum(len(row[3]) for row in rows) - tp
    skipped_gt = sum(len(gt[i]) for i in set(gt).difference(row[0] for row in rows))
    truth_count = sum(map(len, gt.values()))
    return dict(replay, skipped_gt=skipped_gt, full_timeline=metrics(tp, fp, truth_count - tp),
                processed_only=metrics(tp, fp, truth_count - skipped_gt - tp))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("logs", type=Path)
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project))
    runs = {f"phantom{clip}": score(args.logs, args.annotations, clip) for clip in FRAMES}
    assert len({run["profile"] for run in runs.values()}) == 1, "Mixed inference backends"
    total = {key: sum(r[key] for r in runs.values())
             for key in ("source_frames", "center_windows", "processed", "skipped", "seconds")}
    total["detector_fps"] = total["processed"] / total["seconds"]
    total["skip_fraction"] = total["skipped"] / total["center_windows"]
    for scope in ("full_timeline", "processed_only"):
        total[scope] = metrics(*(sum(r[scope][key] for r in runs.values()) for key in ("tp", "fp", "fn")))
    for key in ("frames_encoded", "frames_decoded", "frames_painted", "preview_waiting_replaced"):
        total[key] = sum(r["preview"][key] for r in runs.values())
    total["painted_per_detector_wall_second"] = total["frames_painted"] / total["seconds"]
    print(json.dumps(dict(iou=0.5, resolution=[3840, 2160], source_fps=30000/1001,
                          total=total, clips=runs), indent=2))


if __name__ == "__main__":
    main()
