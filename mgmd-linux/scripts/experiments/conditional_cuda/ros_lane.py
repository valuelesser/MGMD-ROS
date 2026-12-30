"""Single-lane adapter for native 1080p and 4K ROS replay with shared NVENC output."""
import os
from time import perf_counter

import torch

from mgmd_onnx.cuda_parity import ParityPipeline, event, handoff
from .engine import Engine


class ConditionalLane(ParityPipeline):
    def __init__(self, library, width, height, warp, reuse_gray, stack, **kwargs):
        import rospy
        lac, lad = kwargs["enable_lac"], kwargs["enable_lad"]
        if ((width, height) not in ((1920, 1080), (3840, 2160)) or kwargs.get("compute_lanes") != 1
                or kwargs.get("confirm_frames") != (3 if lac and lad else 0)
                or kwargs.get("lad_batch") != lad
                or rospy.get_param("~preview", False) or rospy.get_param("~dispatch_idle", False)):
            raise ValueError("Expected single-lane 1080p or 4K TensorRT replay with shared or no preview")
        kwargs["lad_graph"] = False  # The outer graph already includes single-ROI LAD.
        super().__init__(library, width, height, warp, reuse_gray, stack, **kwargs)
        with torch.cuda.stream(self.tracker_stream):
            self.engine = Engine(os.environ["MGMD_CONDITIONAL_GRAPH"], self.pipes[0], profile=True)
            stack.callback(self.engine.close)
            self.host = torch.empty_like(self.engine.packet, device="cpu", pin_memory=True)
        self.confirmed = self if lac and lad else None
        print(f"Conditional CUDA Graph: LAC={lac} LAD={lad} reuse={lac and lad}", flush=True)

    def observe(self, seq, boxes, reuse_count):
        # Publisher hook for reuse statistics. The graph already updated its snapshot.
        if (seq, len(boxes), reuse_count) != self.published:
            raise RuntimeError("Out-of-order conditional output")

    def reset_after_warmup(self):
        super().reset_after_warmup()
        with torch.cuda.stream(self.tracker_stream):
            self.engine.prev.zero_()

    @torch.inference_mode()
    def track(self, lane, previous, seq):
        candidates, mfe_start, ready = previous.result()
        with torch.cuda.stream(self.tracker_stream):
            handoff(ready, *candidates)
            start = event()
            boxes, scores, count = candidates
            tf = self.pipes[0].tf.step(boxes, scores, seq, count)
            return tf, count, mfe_start, ready, start, event()

    @torch.inference_mode()
    def detect(self, lane, center, previous, gray_start, gray_ready):
        tf, count, mfe_start, mfe_end, tf_start, tf_end = previous.result()
        with torch.cuda.stream(self.tracker_stream):
            center.image.record_stream(self.tracker_stream)
            start = event()
            packet = self.engine.step(center.image, tf, center.seq)
            packet[0, 6:7].copy_(count.reshape(1))
            end = event()
            self.host.copy_(packet, non_blocking=True)
            self.tracker_stream.record_event().synchronize()
        center.compute_finished = perf_counter()
        seq, n, fresh, _, reused, status, _ = map(int, self.host[0].tolist())
        if seq != center.seq or status or not 0 <= reused <= n <= self.engine.capacity:
            raise RuntimeError(f"Invalid detection packet {self.host[0].tolist()}")
        self.published = (seq, n, reused)
        mark = self.engine.classified if self.engine.classified is not None else (end if self.engine.lac else start)
        stages = [gray_start.elapsed_time(gray_ready) + mfe_start.elapsed_time(mfe_end),
                  tf_start.elapsed_time(tf_end), start.elapsed_time(mark) if self.engine.lac else 0.,
                  mark.elapsed_time(end) if self.engine.lad else 0.]
        # windows() drains this result before the sole worker may reuse the host buffer.
        return self.host[1:n+1, :6], self.host[0, 5:6], self.host[0, 6:7], stages, (fresh+reused, reused)
