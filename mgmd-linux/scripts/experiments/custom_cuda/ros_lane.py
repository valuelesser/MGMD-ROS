"""Default single-lane inference for the ROS CUDA publisher."""
import os
from pathlib import Path
from time import perf_counter

import torch

from mgmd.mfe import MFEConfig
from mgmd_onnx.cuda_buf_ccl import BufCcl
from mgmd_onnx.cuda_mfe import CudaMfe
from mgmd_onnx.cuda_parity import SKIPPED_WINDOW, event
from mgmd_onnx.cuda_tf import CudaTf
from .engine import Engine


class CustomLane:
    # Confirmation lives inside Engine. The ROS publisher must not update it.
    confirmed = None

    def __init__(self, library, tf_library, width, height, resident, buf_library,
                 gray, morphology, warp_diff, ransac_graph, reuse_gray):
        dimensions = {(1920, 1080): 15, (3840, 2160): 60}
        if (width, height) not in dimensions:
            raise ValueError("Custom CUDA supports native 1080p and 4K")
        if not (gray and morphology and warp_diff):
            raise ValueError("Custom CUDA requires fused gray and motion libraries")
        os.environ["MGMD_MFE_LIBRARY_DIR"] = str(Path(library).resolve().parent)
        from scripts.experiments.mfe_4k import mfe_experiment
        mfe_experiment.install("score")
        cfg = MFEConfig().apply_recommended()
        cfg.min_area = dimensions[width, height]
        print(f"Custom CUDA candidate_min_area={cfg.min_area}", flush=True)
        self.stream = torch.cuda.Stream()
        self.reuse_gray = reuse_gray
        with torch.cuda.stream(self.stream):
            self.tf = CudaTf(tf_library, track_capacity=12288, det_capacity=3072)
            self.mfe = CudaMfe(cfg, width, height, warp_backend="opencv",
                               ransac_graph=ransac_graph, gray_library=gray,
                               morphology_library=morphology, warp_diff_library=warp_diff)
            self.mfe.resident_regions = resident, self.tf.det_capacity
            self.mfe.buf_ccl = BufCcl(buf_library, width, height, self.stream)
            self.engine = Engine(library, resident, height, width, split_timing=True)
            self.host = torch.empty_like(self.engine.packet, device="cpu", pin_memory=True)

    def reset_after_warmup(self):
        with torch.cuda.stream(self.stream):
            self.tf.reset()
            self.mfe.clear_gray_cache()
            self.engine.prev.zero_()

    def windows(self, source):
        for window, state, marks in source:
            if state is SKIPPED_WINDOW:
                yield window, state, marks
                continue
            with torch.cuda.stream(self.stream):
                for frame in window:
                    if frame.ready is not None:
                        self.stream.wait_event(frame.ready)
                self.center = window[1]
                self.start = event()
                boxes, scores, count = self.mfe.candidates(
                    *(frame.image for frame in window), profile=marks,
                    frame_ids=tuple(frame.seq for frame in window) if self.reuse_gray else None)
                self.mfe_end = event()
                tf = self.tf.step(boxes, scores, self.center.seq, count)
                self.tf_end = event()
                packet = self.engine.step(self.center.image, tf, self.center.seq)
                packet[0, 6:7].copy_(count.reshape(1))
                self.end = event()
                self.host.copy_(packet, non_blocking=True)
                self.ready = self.stream.record_event()
            # Source advances only after the single consumer has called result().
            yield window, self, marks

    def result(self):
        self.ready.synchronize()  # one wait at the ROS output boundary
        self.center.compute_finished = perf_counter()
        seq, n, fresh, _, reused, status, candidates = map(int, self.host[0].tolist())
        if seq != self.center.seq or status or not 0 <= reused <= n <= self.engine.capacity:
            raise RuntimeError(f"Custom CUDA invalid packet at {self.center.seq}: {self.host[0].tolist()}")
        self.data = self.host[1:n+1, :6].tolist()
        # The asynchronous preview must own a snapshot if the slab is reused.
        boxes = self.engine.packet[1:n+1, :6].clone()
        events = [self.start, self.mfe_end, self.tf_end, self.engine.lac_end, self.end]
        stages = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        return boxes, self.host[0,5], candidates, stages, (fresh+reused, reused)
