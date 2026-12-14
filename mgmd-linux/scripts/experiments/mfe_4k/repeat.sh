#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MULTI_VARIANT=tf
if [[ $# == 0 ]]; then set -- tf score solve; fi
for v in "$@"; do
    export MFE_CASE=$v
    clips=(63 08)
    if [[ $v == score ]]; then clips=(08 63); fi
    for c in "${clips[@]}"; do
        bash run_lad_trt.sh "$PWD" "$PWD/project" "/tmp/mgmd-ard-30-phantom$c.mp4" trt full "repeat-$v-$c"
    done
done
python3 - <<'PY'
import json
from pathlib import Path
import sys

from score_multi import read_run
sys.path.insert(0, str(Path("project").resolve()))
report = {}
for clip in ("63", "08"):
    gt = dict(enumerate(json.loads(Path(f"gt-{clip}.json").read_text()), 2))
    report[clip] = {}
    for v in ("tf", "score", "solve"):
        first = json.loads(Path(f"logs/full-{v}-{clip}.json").read_text())
        path = Path(f"logs/repeat-{v}-{clip}")
        assert f"MFE experiment={v}" in path.with_suffix(".log").read_text()
        second = json.loads(path.with_suffix(".json").read_text())
        metrics = read_run(path, gt, "tf")
        metrics["changed_frames"] = sum(a != b for a, b in zip(first, second))
        report[clip][v] = metrics
Path("repeat.json").write_text(json.dumps(report, indent=2)+"\n")
PY
