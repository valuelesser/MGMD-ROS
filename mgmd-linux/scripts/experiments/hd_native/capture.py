#!/usr/bin/env python3
"""Capture detection boxes before ROS serialization can replace the source frame ID."""
from functools import partial
import json
import os
from pathlib import Path

import cuda_pipeline_node as node
from mgmd_onnx import cuda_parity


def main():
    # Keep the 1080p area threshold and increase only the GPU workspace limits.
    cuda_parity.CudaTf = partial(cuda_parity.CudaTf, track_capacity=12288, det_capacity=3072)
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
