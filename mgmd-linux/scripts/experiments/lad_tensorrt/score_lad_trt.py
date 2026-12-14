"""Score 4K phantom08 replay with the same 0.5 IoU matching as the merge audit."""

import argparse
import hashlib
import json
import re
import sys
from xml.etree import ElementTree
from pathlib import Path


def targets_at(path):
    from mgmd.annotations import parse_xml

    size = ElementTree.parse(path).getroot().find("size")
    sx = 3840 / int(size.findtext("width"))
    sy = 2160 / int(size.findtext("height"))
    return [(g.x1 * sx, g.y1 * sy, g.x2 * sx, g.y2 * sy) for g in parse_xml(path).objects]


def match(targets, detections):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    from mgmd.metrics import box_iou

    if not targets or not detections:
        return 0
    # Maximizing the number of thresholded edges matches the 4K merge audit.
    edges = np.array([[box_iou(gt, box) >= .5 for box in detections] for gt in targets])
    row, col = linear_sum_assignment(edges, maximize=True)
    return int(edges[row, col].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--mode", choices=("full", "live"), default="full")
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "project"))
    gt = {seq: targets_at(args.annotations / f"phantom08_{seq:04d}.xml")
          for seq in range(2, 1501)}
    total_targets = sum(map(len, gt.values()))
    results = {}
    for backend in ("ort", "trt"):
        path = args.root / "logs" / f"{backend}-{args.mode}"
        log = path.with_suffix(".log").read_text()
        counts = re.search(r"GPU summary: read=(\d+) processed=(\d+) skipped=(\d+) "
                           r"detection_frames=(\d+) wall=([\d.]+)s", log)
        read, processed, skipped, detected = map(int, counts.groups()[:4])
        seconds = float(counts[5])
        rows = json.loads(path.with_suffix(".json").read_text())
        frames = [row[0] for row in rows]
        assert "Traceback" not in log and "1 detection lane(s)" in log
        assert f"backend={backend} candidate_min_area=60" in log
        assert "batch=True graph=True" in log
        assert backend == "ort" or len(re.findall(r"LAD TensorRT 10\.7\.0 FP16 batch=", log)) == 4
        assert read == 1501 and processed + skipped == 1499 and len(rows) == processed
        assert frames == sorted(set(frames)) and all(seq in gt for seq in frames)
        assert sum(bool(boxes) for _, _, _, boxes in rows) == detected
        assert all((w, h) == (3840, 2160) for _, w, h, _ in rows)
        if args.mode == "full":
            assert frames == list(gt)
        tp = sum(match(gt[seq], boxes) for seq, _, _, boxes in rows)
        fp = sum(len(boxes) for _, _, _, boxes in rows) - tp
        stages = re.search(r"GPU stages \(ms mean/p95\): (.+?);", log)[1]
        latency = re.search(r"GPU source-to-publish latency \(ms p50/p95\): ([\d.]+)/([\d.]+)", log)
        fn = total_targets - tp
        results[backend] = {
            "read": read,
            "processed": processed,
            "skipped": skipped,
            "detection_frames": detected,
            "seconds": seconds,
            "fps": processed / seconds,
            "stage_ms_mean_p95": {k: [float(a), float(b)] for k, a, b in
                                  re.findall(r"(\w+)=([\d.]+)/([\d.]+)", stages)},
            "source_latency_ms_p50_p95": list(map(float, latency.groups())) if latency else None,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / total_targets if total_targets else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        }
    libraries = args.root / "project" / "lib"
    summary = {
        "base_commit": "ee31df8",
        "clip": "phantom08",
        "mode": args.mode,
        "resolution": [3840, 2160],
        "source_rate": "30000/1001",
        "gpu": "RTX 3050 Laptop GPU",
        "python": sys.version.split()[0],
        "onnxruntime": "1.19.2",
        "tensorrt": "10.7.0",
        "tensorrt_builder_optimization_level": 1,
        "candidate_min_area": 60,
        "lanes": 1,
        "lad_batches": [1, 2, 3, 4],
        "lad_single_cuda_graph": True,
        "warmup": 12,
        "preview": False,
        "iou": 0.5,
        "target_count": total_targets,
        "library_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(libraries.glob("*.so"))},
        "results": results,
    }
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
