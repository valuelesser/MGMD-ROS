#!/usr/bin/env python3
"""Score live 4K MvDT dataset4/cam3 against its visible target centers."""
import argparse
import csv
import json
import math
from pathlib import Path

from score_4k_preview import metrics, read_replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path)
    parser.add_argument("annotations", type=Path, help="Derived D4_cam3.csv")
    args = parser.parse_args()
    name = "dataset4-cam3"
    replay, rows = read_replay(args.logs, name, 10933)
    with args.annotations.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    assert [int(row["frame"]) for row in records] == list(range(replay["source_frames"]))
    # Detection capture writes one-based center IDs; MvDT CSV uses zero-based frame IDs.
    visible = {i + 1: (float(row["cx"]), float(row["cy"]))
               for i, row in enumerate(records[1:-1], start=1)
               if row["visible"] == "1" and row["out_of_frame"] == "0"}
    assert all(math.isfinite(x) and math.isfinite(y) for x, y in visible.values())
    processed_ids = {seq for seq, _, _, _ in rows}
    prediction_count = sum(len(row[3]) for row in rows)
    missed = math.inf
    nearest = {}
    for seq, _, _, boxes in rows:
        if seq in visible:
            x, y = visible[seq]
            nearest[seq] = min((math.hypot((x1 + x2) / 2 - x, (y1 + y2) / 2 - y)
                                for x1, y1, x2, y2 in boxes), default=missed)
    scores = {}
    for radius in (10, 20, 50, 100):
        tp = sum(d <= radius for d in nearest.values())
        fp = prediction_count - tp
        scores[str(radius)] = dict(
            full_timeline=metrics(tp, fp, len(visible) - tp),
            processed_only=metrics(tp, fp, len(visible.keys() & processed_ids) - tp),
        )
    view = json.loads((args.logs / f"{name}-live-summary.json").read_text())
    print(json.dumps(dict(
        source=name, resolution=[3840, 2160], scheduled_fps=view["source_fps"],
        visible_centers=len(visible), skipped_visible_centers=len(visible.keys() - processed_ids),
        center_radius_px=scores, **replay), indent=2))


if __name__ == "__main__":
    main()
