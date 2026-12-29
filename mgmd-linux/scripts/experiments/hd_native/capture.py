#!/usr/bin/env python3
"""Capture detection boxes before ROS serialization can replace the source frame ID."""
import json
import os
from pathlib import Path

import cuda_pipeline_node as node


def main():
    profile = os.environ.get("MGMD_HD_PROFILE", "custom")
    print(f"Native detection profile={profile}", flush=True)
    if profile != "custom":
        from scripts.experiments.lad_tensorrt.bench_lad_trt import configure_replay
        backend, variant = {"baseline": ("ort", "base"), "optimized": ("trt", "tf")}[profile]
        configure_replay(backend, variant, min_area=15)
    rows = []
    build = node.build_detection_array

    def capture(header, width, height, boxes, scores, *args, **kwargs):
        rows.append([header.seq + 1, width, height, boxes])
        return build(header, width, height, boxes, scores, *args, **kwargs)

    node.build_detection_array = capture
    node.main()
    Path(os.environ["MGMD_CAPTURE"]).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
