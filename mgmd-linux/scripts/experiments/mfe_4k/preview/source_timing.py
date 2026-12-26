"""Read presentation timestamps in display order for the NVDEC file replay."""
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys


def probe(video, leading):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,time_base:packet=pts", "-of", "json", video,
    ])
    info = json.loads(result)
    stream = info["streams"][0]
    # NVDEC returns display order. ARD-MAV clips can have leading edit-list frames.
    pts = sorted(packet["pts"] for packet in info["packets"])[leading:]
    if len(pts) < 3 or any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError(f"Invalid video timestamps: {video}")
    tick = float(Fraction(stream["time_base"]))
    times = [(value - pts[0]) * tick for value in pts]
    # MP4 edit lists can skew avg_frame_rate even for perfectly regular timestamps.
    if all(b - a == pts[1] - pts[0] for a, b in zip(pts, pts[1:])):
        rate = 1.0 / times[1]
    else:
        rate = float(Fraction(stream["avg_frame_rate"]))
    if rate <= 0:
        raise ValueError(f"Invalid video frame rate: {video}")
    return stream["width"], stream["height"], rate, times


if __name__ == "__main__":
    width, height, rate, times = probe(sys.argv[1], int(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(times))
    print(width, height, rate)
