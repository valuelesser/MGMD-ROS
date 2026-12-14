"""Score matched 4K center frames. Input paths use the 4K source timeline."""
import argparse
import json
import re
import sys
from pathlib import Path

from score_lad_trt import match, targets_at


FRAMES = {"08": 1501, "30": 1498, "58": 2218, "63": 1799, "70": 1349}


def metrics(n, seconds, tp, fp, fn):
    return dict(windows=n, seconds=seconds, fps=n / seconds, tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else 0,
                recall=tp / (tp + fn) if tp + fn else 0,
                f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)


def read_run(path, gt, variant):
    log = path.with_suffix(".log").read_text()
    if "Traceback" in log or "candidate_min_area=60" not in log:
        raise ValueError(path)
    assert "batch=True graph=True" in log and "1 detection lane(s)" in log
    assert log.count("LAD TensorRT 10.7.0 FP16 batch=") == 4
    assert ("LAC TensorRT 10.7.0 FP16" in log) == (variant != "base")
    if variant != "base":
        assert f"Replay variant={variant}" in log
    counts = re.search(r"GPU summary: read=(\d+) processed=(\d+) skipped=(\d+) "
                       r"detection_frames=(\d+) wall=([\d.]+)s", log)
    read, processed, skipped, detected = map(int, counts.groups()[:4])
    assert read == len(gt) + 2 and processed == len(gt) and skipped == 0
    rows = json.loads(path.with_suffix(".json").read_text())
    assert [r[0] for r in rows] == list(gt)
    assert all((r[1], r[2]) == (3840, 2160) for r in rows)
    assert sum(bool(r[3]) for r in rows) == detected
    tp = sum(match(gt[n], boxes) for n, _, _, boxes in rows)
    fp = sum(len(r[3]) for r in rows) - tp
    result = metrics(processed, float(counts[5]), tp, fp, sum(map(len, gt.values())) - tp)
    stages = re.search(r"GPU stages \(ms mean/p95\): (.+?);", log)[1]
    result["stage_ms_mean_p95"] = {k: [float(a), float(b)] for k, a, b in
                                   re.findall(r"(\w+)=([\d.]+)/([\d.]+)", stages)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--clips", nargs="+", default=list(FRAMES))
    parser.add_argument("--variants", nargs="+", default=["base", "lac", "crop", "tf", "mfe"])
    args = parser.parse_args()
    sys.path.insert(0, str(args.project))
    root = Path(__file__).resolve().parent
    results = {}
    for clip in args.clips:
        name = "phantom" + clip
        end = FRAMES[clip] if args.full else 202
        gt = {n: targets_at(args.annotations / name / f"{name}_{n:04d}.xml")
              for n in range(2, end)}
        prefix = "full-" if args.full else ""
        results[name] = {v: read_run(root / "logs" / f"{prefix}{v}-{clip}", gt, v)
                         for v in args.variants}
    overall = {}
    for v in args.variants:
        runs = [clip[v] for clip in results.values()]
        pooled = metrics(*(sum(r[k] for r in runs) for k in ("windows", "seconds", "tp", "fp", "fn")))
        pooled["stage_mean_ms"] = {
            stage: sum(r["stage_ms_mean_p95"][stage][0] * r["windows"] for r in runs) / pooled["windows"]
            for stage in ("MFE", "TF", "LAC", "LAD")}
        overall[v] = pooled
    print(json.dumps(dict(baseline="4397871", full=args.full, iou=.5, min_area=60, skipped=0,
                          clips=results, overall=overall), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
