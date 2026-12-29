"""Receive real ROS1 detection messages during unpaced and source-rate playback."""
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import rosgraph
import rospy
from mav_tracker_msgs.msg import DetectionArray


def check(command, work, height, live, limit):
    label = f"{height}p-{'live' if live else 'fixed'}"
    path = work/(label+".log")
    video = "/data/videos/phantom30.mp4" if height == 1080 else "/tmp/mgmd-ard-30-phantom30.mp4"
    args = command + [f"video:={video}", f"decoder_leading_frames:={25 if height == 1080 else 0}",
                      f"limit:={limit}", "rate:=29.97002997002997", f"realtime:={str(live).lower()}"]
    messages = []
    sub = rospy.Subscriber("/mav/detections", DetectionArray, messages.append, queue_size=256)
    try:
        with path.open("w") as log:
            subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=240)
    finally:
        sub.unregister()
    text = path.read_text()
    summary = re.search(r"GPU summary: read=(\d+) processed=(\d+) skipped=(\d+) detection_frames=(\d+) wall=([\d.]+)s", text)
    precision = "FP16/FP32" if os.getenv("MGMD_LAD_PRECISION", "fp16") == "fp16" else "FP32"
    if not summary or "Traceback" in text or f"Custom CUDA {precision}:" not in text:
        raise RuntimeError(text[-3000:])
    read, done, skipped, nonempty = map(int, summary.groups()[:4])
    assert read == limit and done + skipped == limit-2 and (live or not skipped)
    assert len(messages) == done and sum(bool(m.detections) for m in messages) == nonempty > 0
    rows = [d for m in messages for d in m.detections]
    reused = sum(d.source == "tf" for d in rows)
    assert all((m.image_width, m.image_height) == (height*16//9, height) for m in messages)
    assert all(math.isfinite(t) and t >= 0 for m in messages
               for t in (m.mfe_ms, m.tf_ms, m.lac_ms, m.lad_ms))
    assert all(d.track_id >= 0 and 0 <= d.confidence <= 1 and d.source in ("tf","lad")
               and 0 <= d.x1 <= d.x2 <= height*16//9 and 0 <= d.y1 <= d.y2 <= height for d in rows)
    assert all(len({d.track_id for d in m.detections}) == len(m.detections) for m in messages)
    assert 0 < reused < len(rows)
    if not live and height == 1080 and limit == 1498:
        assert (len(rows), reused) == (1408,1107)
    result = dict(label=label, precision=precision, read=read, received=done, skipped=skipped, nonempty=nonempty,
                  detections=len(rows), reused=reused, fps=done/float(summary.group(5)))
    print(result, flush=True)
    return result


def main(work, command):
    with (work/"master.log").open("w") as log:
        master = subprocess.Popen(["roscore", "-p", command[2]], stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(100):
            if master.poll() is not None:
                raise RuntimeError("Private master exited")
            if rosgraph.is_master_online():
                break
            time.sleep(.1)
        else:
            raise RuntimeError("Private master failed to start")
        rospy.init_node("custom_cuda_probe", anonymous=True, disable_signals=True)
        results = []
        for height, live in [(1080, False), (1080, True), (2160, True)]:
            results.append(check(command, work, height, live, 1498))
            (work/"ros.json").write_text(json.dumps(results, indent=2)+"\n")
    finally:
        rospy.signal_shutdown("probe finished")
        if master.poll() is None:
            master.send_signal(signal.SIGINT)
            master.wait(timeout=30)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    main(Path(sys.argv[1]), sys.argv[2:])
