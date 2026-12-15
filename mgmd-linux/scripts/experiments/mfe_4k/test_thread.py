"""Deterministic queue-overload test on CUDA without a ROS master."""
from threading import Event
from time import perf_counter
from types import SimpleNamespace

from std_msgs.msg import Header
import torch

from mgmd_onnx.async_preview import AsyncPreview
from mgmd_onnx.cuda_preview import CudaPreview


class Sink:
    def __init__(self):
        self.busy = Event()
        self.allow = Event()
        self.messages = []

    def publish(self, message):
        self.busy.set()
        assert self.allow.wait(10)
        self.messages.append((message.header.seq, message.data))


def test():
    sink = Sink()
    frames = [SimpleNamespace(image=torch.full((240, 320, 3), k, device="cuda", dtype=torch.uint8),
                              seq=k, ready=None, input_started=perf_counter()) for k in range(4)]
    boxes = torch.tensor([[50, 80, 100, 130, .9, 2]], device="cuda")
    with torch.cuda.stream(torch.cuda.Stream()):
        compositor = CudaPreview("/tmp/mgmd-cuda-preview.so", frames[0].image)
    worker = AsyncPreview(compositor, sink, perf_counter(), 30)
    try:
        worker.submit(frames[0], Header(seq=0))
        assert sink.busy.wait(10)
        worker.submit(frames[1], Header(seq=1))
        worker.submit(frames[2], Header(seq=2), boxes, ["2"], perf_counter())
        worker.submit(frames[3], Header(seq=3), boxes, ["3"], perf_counter())
        boxes.zero_()
    finally:
        sink.allow.set()
        worker.close()
    assert (worker.dropped, worker.dropped_raw, worker.published, worker.raw) == (2, 1, 2, 1)
    reference = CudaPreview("/tmp/mgmd-cuda-preview.so", frames[0].image)
    reference.draw(frames[3].image, torch.tensor([[50, 80, 100, 130, .9, 2]], device="cuda"), ["3"])
    assert sink.messages == [(0, frames[0].image.cpu().numpy().tobytes()),
                             (3, reference.download().tobytes())]
    print("PASS: raw image, latest frame, matching boxes/HUD, overwrite counts and drain")


if __name__ == "__main__":
    test()
