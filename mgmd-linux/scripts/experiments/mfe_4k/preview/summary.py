import json
from pathlib import Path
import re
import sys

import numpy as np

root = Path(sys.argv[1])
enc = json.loads(root.with_name(root.name + "-encode.json").read_text())
view = json.loads(root.with_name(root.name + "-viewer.json").read_text())
log = root.with_suffix(".log").read_text()
assert not view["error"] and view["drained"], view["error"]
assert "process has finished cleanly" in log and "Traceback" not in log
rows = enc["frames"]
drawn = view["paint"]
assert 1 < len(drawn) <= view["decoded"] == view["received"] == len(rows)
assert view["decoder"] == "NVDEC" and view["cuda_frames"] == len(rows)
expected = {r[0]: r for r in rows}
ids = [r[0] for r in drawn]
assert ids == sorted(set(ids)) and set(ids) <= set(expected)
assert all((r[1] <= r[2] <= r[3] <= r[4]) for r in drawn)
m = re.search(r"GPU summary: read=(\d+) processed=(\d+) skipped=(\d+) detection_frames=(\d+) wall=([\d.]+)s", log)
read, analyzed, skipped = map(int, m.groups()[:3])
assert analyzed + skipped == read - 2 == len(rows) + enc["dropped"]

def stats(v):
    return {name: float(np.percentile(v, p)) for name, p in (("p50", 50), ("p95", 95))}

report = dict(
    source=sys.argv[2], source_frames=read, source_fps=float(sys.argv[3]), encoded_size=enc.get("encoded_size", [3840, 2160]),
    displayed_size=view.get("displayed_size", [1280, 720]), detector_fps=analyzed / float(m[5]),
    detector_windows=analyzed, detector_skipped=skipped,
    frames_encoded=len(rows), frames_decoded=view["decoded"], frames_painted=len(drawn),
    decoder=view["decoder"], cuda_frames=view["cuda_frames"], rgb_conversion=view["rgb_conversion"],
    preview_waiting_replaced=enc["dropped"],
    encode_fps=(len(rows)-1)/(rows[-1][4]-rows[0][4]),
    paint_fps=(len(drawn)-1)*1e9/(drawn[-1][4]-drawn[0][4]),
    source_to_encoded_ms=stats([(r[4]-r[1])*1000 for r in rows]),
    source_to_paint_ms=stats([(r[4]-r[1])/1e6 for r in drawn]),
    receive_to_paint_ms=stats([(r[4]-r[2])/1e6 for r in drawn]),
    paint_after_detection_s=drawn[-1][4]/1e9 - enc["detector_end"],
)
if "decoded_size" in view:
    report["decoded_size"] = view["decoded_size"]
    assert report["decoded_size"] == report["encoded_size"]
root.with_name(root.name+"-summary.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
