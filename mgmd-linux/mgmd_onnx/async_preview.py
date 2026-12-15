"""Single-consumer CUDA preview with at most one waiting frame."""
from collections import defaultdict
from threading import Condition, Thread
from time import perf_counter

import torch
from sensor_msgs.msg import Image


class AsyncPreview:
    def __init__(self, compositor, publisher, started, rate):
        self.gpu = compositor
        self.started, self.rate = started, rate
        self.publisher = publisher
        self.condition = Condition()
        self.pending = self.error = None
        self.closed = False
        self.dropped = self.dropped_raw = self.raw = self.published = 0
        self.intervals = []
        self.times = defaultdict(list)
        self.previous = None
        self.thread = Thread(target=self._run, name="cuda-preview")
        self.thread.start()

    def _check(self):
        if self.error is not None:
            raise RuntimeError("Asynchronous preview failed") from self.error

    def submit(self, frame, header, boxes=None, lines=None, detected_at=None):
        # Keep the entire frame (including the OpenCV owner) until download.
        # The detector can recycle its output before the worker reads it.
        snapshot = None if boxes is None else boxes.clone()
        ready = torch.cuda.current_stream(frame.image.device).record_event()
        with self.condition:
            self._check()
            if self.closed:
                raise RuntimeError("Preview already closed")
            if self.pending is not None:
                self.dropped += 1
                self.dropped_raw += self.pending[2] is None
            self.pending = (frame, header, snapshot, lines, detected_at, ready, perf_counter())
            self.condition.notify()

    def _run(self):
        try:
            with torch.inference_mode(), torch.cuda.stream(self.gpu.stream):
                while True:
                    with self.condition:
                        self.condition.wait_for(lambda: self.pending is not None or self.closed)
                        if self.pending is None:
                            return
                        item, self.pending = self.pending, None
                    self._publish(*item)
                    del item
        except BaseException as exc:
            with self.condition:
                self.error = exc

    def _publish(self, frame, header, boxes, lines, detected_at, ready, queued):
        self.times["preview_queue"].append(1000 * (perf_counter() - queued))
        self.gpu.stream.wait_event(ready)
        if frame.ready is not None:
            self.gpu.stream.wait_event(frame.ready)
        if boxes is None:
            self.gpu.host_image.copy_(frame.image, non_blocking=True)
            self.gpu.stream.synchronize()
            image = self.gpu.host_image.numpy()
            self.raw += 1
        else:
            self.gpu.draw(frame.image, boxes, lines)
            image = self.gpu.download()
        h, w = image.shape[:2]
        self.publisher.publish(Image(header=header, height=h, width=w, encoding="bgr8",
                                     step=w * 3, data=image.tobytes()))
        now = perf_counter()
        self.published += 1
        if self.previous is not None:
            self.intervals.append(1000 * (now - self.previous))
        self.previous = now
        if boxes is not None:
            self.times["input_to_preview"].append(1000 * (now - frame.input_started))
            self.times["publish_detection_to_preview"].append(1000 * (now - detected_at))
            if self.rate:
                due = self.started + frame.seq / self.rate
                self.times["source_to_preview"].append(1000 * (now - due))

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.thread.join()
        self._check()
