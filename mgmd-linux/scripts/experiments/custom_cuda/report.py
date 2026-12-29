"""Aggregate complete paired suites, rejecting gaps and duplicate clips."""
import argparse
import json
from pathlib import Path


def summarize(rows):
    result = {field: sum(row[field] for row in rows)
              for field in ("windows", "multi_batch_windows", "reused", "xyxy_or_id_differences")}
    result["max_lad"] = max(row["max_lad"] for row in rows)
    result["clips"] = len(rows)
    for backend in ("custom", "trt"):
        tp, fp, fn = (sum(row["scores"][backend][metric] for row in rows)
                      for metric in ("tp", "fp", "fn"))
        result[backend] = dict(tp=tp, fp=fp, fn=fn, precision=tp/(tp+fp) if tp+fp else 0,
                               recall=tp/(tp+fn) if tp+fn else 0,
                               f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    return result


def report(directory):
    manifest = Path(__file__).resolve().parents[1]/"hd_native/manifest.tsv"
    expected = {f"1080p-{name}": int(n)-2 for name, _, _, n in
                (line.split() for line in manifest.read_text().splitlines())}
    for key in ("08","30","58","63","70"):
        expected["2160p-phantom"+key] = expected["1080p-phantom"+key]
    expected["2160p-cam3"] = 10931
    rows = {}
    for key, windows in expected.items():
        row = json.loads((directory/(key+".json")).read_text())
        if f"{row['height']}p-{row['clip']}" != key or row["windows"] != windows:
            raise ValueError(f"Invalid coverage for {key}")
        a, b = row["scores"]["custom"], row["scores"]["trt"]
        if a["tp"] + a["fn"] != b["tp"] + b["fn"]:
            raise ValueError(f"Different ground truth for {key}")
        rows[key] = row
    precisions = {row.get("lad_precision", "fp32") for row in rows.values()}
    if len(precisions) != 1:
        raise ValueError("Cannot aggregate different LAD precisions")
    totals = {
        "hd_iou_025": summarize([r for r in rows.values() if r["height"] == 1080]),
        "uhd_iou_050": summarize([r for r in rows.values() if r["height"] == 2160 and r["clip"] != "cam3"]),
        "cam3_radius_20": summarize([rows["2160p-cam3"]]),
    }
    return dict(mode="paired_offline", lad_precision=precisions.pop(), groups=totals, clips=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.directory), indent=2, allow_nan=False))
