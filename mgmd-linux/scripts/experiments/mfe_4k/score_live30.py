"""Check real-time 4K window accounting and distinguish display from inference."""
import json
import re
from pathlib import Path

from score_multi import FRAMES

root = Path(__file__).resolve().parent
out = dict(rate_hz=30, variant="solve", min_area=60, window=[1280, 720],
           source=[3840, 2160], display="WSLg", views={})
for view, clips in (("qt", FRAMES), ("plain", ("63", "08"))):
    entries = {}
    for clip in clips:
        p = root / "logs" / f"wsl30-{view}-{clip}"
        log = p.with_suffix(".log").read_text()
        for check in ("MFE experiment=solve", "Replay variant=tf", "candidate_min_area=60",
                      "/cuda_pipeline/rate: 30.0", "/cuda_pipeline/realtime: True",
                      f"/cuda_pipeline/preview: {view == 'qt'}", "1 detection lane(s)",
                      "GPU warmup: 12 windows", "LAC TensorRT 10.7.0 FP16"):
            assert check in log, (clip, check)
        assert log.count("LAD TensorRT 10.7.0 FP16") == 4
        assert "Traceback" not in log and "exit code" not in log and "process has finished cleanly" in log
        summary = re.search(r"GPU summary: read=(\d+) processed=(\d+) skipped=(\d+) "
                            r"detection_frames=(\d+) wall=([\d.]+)s", log)
        n, done, skip, detected = map(int, summary.groups()[:4])
        sec = float(summary[5])
        assert n == FRAMES[clip] and done + skip == n-2
        rows = json.loads(p.with_suffix(".json").read_text())
        ids = [r[0] for r in rows]
        assert sorted(set(ids)) == ids and 2 <= min(ids) <= max(ids) <= n-1
        assert len(rows) == done and sum(bool(r[3]) for r in rows) == detected
        assert all(r[1:3] == [3840, 2160] for r in rows)
        intervals = json.loads(log.split("GPU output interval (ms): ")[1].splitlines()[0])
        latency = json.loads(log.split("GPU frame latency (ms): ")[1].splitlines()[0])
        assert intervals["detection"]["n"] == done-1
        result = dict(read=n, windows=n-2, processed=done, skipped=skip, seconds=sec,
                      detection_fps=done/sec, skipped_fraction=skip/(n-2),
                      intervals_ms=intervals, latency_ms=latency,
                      max_consecutive_skipped=max(b-a-1 for a, b in zip([1]+ids, ids+[n])))
        if view == "qt":
            pub, raw = map(int, re.search(r"GPU preview summary: published=(\d+) raw_skipped=(\d+)",
                                          log).groups())
            assert pub == done+skip and raw == skip and intervals["preview"]["n"] == pub-1
            viewer = re.search(r"Qt preview summary: received=(\d+) painted=(\d+) fps=([\d.]+) "
                               r"interval_p50_ms=([\d.]+) interval_p95_ms=([\d.]+)", log)
            assert 0 < int(viewer[2]) <= int(viewer[1]) <= pub
            result.update(published=pub, raw=raw, received=int(viewer[1]), painted=int(viewer[2]),
                          qt_fps=float(viewer[3]), qt_p50_ms=float(viewer[4]), qt_p95_ms=float(viewer[5]))
        entries[clip] = result
    total = {k: sum(r[k] for r in entries.values()) for k in
             ("windows", "processed", "skipped", "seconds")}
    total.update(detection_fps=total["processed"]/total["seconds"],
                 skipped_fraction=total["skipped"]/total["windows"])
    if view == "qt":
        for key in ("published", "received", "painted"):
            total[key] = sum(r[key] for r in entries.values())
        total["painted_per_wall_second"] = total["painted"]/total["seconds"]
    out["views"][view] = dict(clips=entries, total=total)
print(json.dumps(out, indent=2, allow_nan=False))
