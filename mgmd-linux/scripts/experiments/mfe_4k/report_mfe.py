"""Evaluate the MFE ablations with the unmodified §8.2 XML and matching rules."""
import hashlib
import json
import re
import sys
from pathlib import Path

from score_multi import FRAMES, metrics, read_run, targets_at

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "project"))
cases = ("tf", "edge", "sparse", "pack", "dual", "score", "solve")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(annotations):
    for c, n in FRAMES.items():
        name = "phantom" + c
        data = [targets_at(annotations / name / f"{name}_{i:04d}.xml") for i in range(2, n)]
        (ROOT / f"gt-{c}.json").write_text(json.dumps(data))
        print(name, len(data), flush=True)


def summarize(variants):
    assert variants[0] == "tf"
    results, plans = {}, None
    for c, n in FRAMES.items():
        gt = dict(enumerate(json.loads((ROOT / f"gt-{c}.json").read_text()), 2))
        assert len(gt) == n - 2
        clip = results["phantom"+c] = {}
        for variant in variants:
            p = ROOT / "logs" / f"full-{variant}-{c}"
            log = p.with_suffix(".log").read_text()
            assert "ransac_graph=True fused_gray=True" in log
            active = re.findall(r"MFE experiment=(\w+)", log)
            assert active == [variant] or (variant == "tf" and not active)
            ids = sorted(re.findall(r"plan=([0-9a-f]{64})", log))
            if plans is None:
                plans = ids
            assert len(ids) == 5 and ids == plans
            # Every MFE variant retains the same TF, crop, LAD and LAC configuration.
            rec = clip[variant] = read_run(p, gt, "tf")
            interval = log.split("GPU output interval (ms): ", 1)[1].splitlines()[0]
            rec["output_interval_ms"] = json.loads(interval)["detection"]
            assert rec["output_interval_ms"]["n"] == n-3
            rows = json.loads(p.with_suffix(".json").read_text())
            if variant == "tf":
                reference = rows
            rec["different_frames"] = sum(a != b for a, b in zip(rows, reference))
            rec["output_sha256"] = digest(p.with_suffix(".json"))
    overall = {}
    for v in variants:
        runs = [clip[v] for clip in results.values()]
        pooled = metrics(*(sum(r[k] for r in runs) for k in ("windows", "seconds", "tp", "fp", "fn")))
        pooled["stage_mean_ms"] = {
            stage: sum(r["stage_ms_mean_p95"][stage][0]*r["windows"] for r in runs)/pooled["windows"]
            for stage in ("MFE", "TF", "LAC", "LAD")}
        pooled["changed_frames"] = sum(r["different_frames"] for r in runs)
        pooled["min_delta_pp"] = {
            k: 100*min(clip[v][k]-clip["tf"][k] for clip in results.values())
            for k in ("precision", "recall", "f1")}
        assert pooled["windows"] == 8355
        overall[v] = pooled
    artifacts = [*ROOT.glob("*.so"), *(ROOT / "project/lib").glob("*.so"),
                 *(ROOT / "engines" / f"fp16-o1-{k}.plan" for k in plans)]
    print(json.dumps(dict(baseline="657d8e3 tf", full=True, iou=.5, min_area=60,
                          skipped=0, clips=results, overall=overall,
                          sha256={p.name: digest(p) for p in sorted(artifacts)}),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["prepare"]:
        prepare(Path("/data/annotations"))
    else:
        summarize(sys.argv[1:] or cases)
