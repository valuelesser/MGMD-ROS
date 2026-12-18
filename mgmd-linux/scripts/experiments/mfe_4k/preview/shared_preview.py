import ctypes as C
from fractions import Fraction
import json
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Condition, Thread
from time import perf_counter

import torch
from mgmd_onnx.cuda_preview import CudaPreview

root = Path(__file__).resolve().parent
P, U, S = C.c_void_p, C.c_uint64, C.c_size_t
driver = C.CDLL("libcuda.so.1")


class Location(C.Structure):
    _fields_ = [("type", C.c_int), ("id", C.c_int)]


class Allocation(C.Structure):
    _fields_ = [("type", C.c_int), ("handles", C.c_int), ("location", Location),
                ("windows_metadata", P), ("flags", U)]


class Access(C.Structure):
    _fields_ = [("location", Location), ("flags", C.c_int)]


def check(func, *args):
    status = getattr(driver, func)(*args)
    if status:
        description = C.c_char_p()
        driver.cuGetErrorName(status, C.byref(description))
        raise RuntimeError(f"{func}: {description.value.decode()}")


class FrameMemory:
    def __init__(self, height, width, fd=None, size=None):
        torch.empty(0, device="cuda")
        self.handle = U()
        self.address = U()
        self.fd = fd
        self.size = size
        self.imported = fd is not None
        if not self.imported:
            allocation = Allocation(1, 1, Location(1, 0), None, 0)
            granularity = S()
            check("cuMemGetAllocationGranularity", C.byref(granularity), C.byref(allocation), 0)
            count = height * width * 3
            self.size = (count + granularity.value - 1) // granularity.value * granularity.value
            check("cuMemCreate", C.byref(self.handle), S(self.size), C.byref(allocation), U(0))
            export = C.c_int()
            check("cuMemExportToShareableHandle", C.byref(export), self.handle, 1, U(0))
            self.fd = export.value
        else:
            check("cuMemImportFromShareableHandle", C.byref(self.handle), P(fd), 1)
        check("cuMemAddressReserve", C.byref(self.address), S(self.size), S(0), U(0), U(0))
        check("cuMemMap", self.address, S(self.size), S(0), self.handle, U(0))
        access = Access(Location(1, 0), 3)
        check("cuMemSetAccess", self.address, S(self.size), C.byref(access), S(1))
        self.__cuda_array_interface__ = {
            "version": 2, "shape": (height, width, 3), "strides": (width * 3, 3, 1),
            "typestr": "|u1", "data": (self.address.value, False),
        }
        self.tensor = torch.as_tensor(self, device="cuda")
        assert self.tensor.data_ptr() == self.address.value

    def close(self):
        del self.tensor
        check("cuMemUnmap", self.address, S(self.size))
        check("cuMemAddressFree", self.address, S(self.size))
        check("cuMemRelease", self.handle)
        os.close(self.fd)


class Producer:
    def __init__(self, width, height, path, compositor, rate):
        self.memory = FrameMemory(height, width)
        parent, child = socket.socketpair()
        self.channel = Connection(parent.detach())
        fps = Fraction(rate).limit_denominator(100_000)
        self.proc = subprocess.Popen(
            [sys.executable, __file__, str(child.fileno()), str(self.memory.fd),
             str(self.memory.size), str(width), str(height), str(path), compositor,
             str(fps.numerator), str(fps.denominator)],
            pass_fds=(child.fileno(), self.memory.fd),
        )
        child.close()
        self.condition = Condition()
        self.pending = None
        self.error = None
        self.closed = False
        self.finalized = False
        self.dropped = 0
        self.rows = []
        try:
            if not self.channel.poll(15) or self.channel.recv() != "ready":
                raise RuntimeError("NVENC consumer did not start")
        except BaseException:
            self.channel.close()
            self.proc.terminate()
            self.proc.wait(timeout=8)
            self.memory.close()
            raise
        self.thread = Thread(target=self.run, name="decoded-frame-handoff")
        self.thread.start()

    def submit(self, frame, boxes, text, due):
        with self.condition:
            if self.error:
                raise RuntimeError("GPU frame handoff failed") from self.error
            if self.pending is not None:
                self.dropped += 1
            self.pending = frame, boxes, text, due, perf_counter()
            self.condition.notify()

    def run(self):
        try:
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream), torch.inference_mode():
                while True:
                    with self.condition:
                        self.condition.wait_for(lambda: self.pending is not None or self.closed)
                        if self.pending is None:
                            return
                        frame, boxes, text, due, queued = self.pending
                        self.pending = None
                    if frame.ready is not None:
                        stream.wait_event(frame.ready)
                    self.memory.tensor.copy_(frame.image, non_blocking=True)
                    stream.synchronize()
                    transferred = perf_counter()
                    self.channel.send((frame.seq, boxes, text, round(due * 1e9)))
                    if not self.channel.poll(10):
                        raise TimeoutError("NVENC consumer did not acknowledge frame")
                    seq, finished = self.channel.recv()
                    if seq != frame.seq:
                        raise RuntimeError(f"Unexpected NVENC frame acknowledgment: {seq}")
                    self.rows.append([seq, due, queued, transferred, finished, len(boxes)])
        except BaseException as error:
            with self.condition:
                self.error = error

    def close(self):
        if self.finalized:
            return
        self.finalized = True
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.thread.join()
        try:
            if self.error:
                raise RuntimeError("GPU frame handoff failed") from self.error
            self.channel.send(None)
            if self.proc.wait(timeout=15):
                raise RuntimeError("NVENC consumer exited with an error")
        finally:
            self.channel.close()
            if self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(timeout=8)
            self.memory.close()


def consume(pipe, fd, size, width, height, output, compositor, numerator, denominator):
    memory = FrameMemory(height, width, fd, size)
    channel = Connection(pipe)
    preview = CudaPreview(compositor, memory.tensor)
    bgra = torch.empty((height, width, 4), device="cuda", dtype=torch.uint8)
    bgra[:, :, 3] = 255
    nvenc = C.CDLL(str(root / "encode.so"))
    nvenc.mgmd_encoder_open.argtypes = [C.c_char_p, C.c_uint, C.c_uint, C.c_uint, P, C.c_uint, C.c_uint]
    nvenc.mgmd_encoder_open.restype = P
    nvenc.mgmd_encoder_write.argtypes = [P, C.c_ulonglong, C.c_ulonglong]
    nvenc.mgmd_encoder_close.argtypes = [P]
    encoder = nvenc.mgmd_encoder_open(os.fsencode(output), width, height, bgra.stride(0), bgra.data_ptr(), numerator, denominator)
    if not encoder:
        raise RuntimeError("GPU NVENC initialization failed")
    try:
        channel.send("ready")
        while True:
            message = channel.recv()
            if message is None:
                break
            seq, boxes, text, due_ns = message
            rows = torch.tensor(boxes, device="cuda", dtype=torch.float32).reshape(-1, 6)
            preview.draw(memory.tensor, rows, text)
            bgra[:, :, :3].copy_(preview.image)
            preview.stream.synchronize()
            if nvenc.mgmd_encoder_write(encoder, seq, due_ns):
                raise RuntimeError("NVENC encoding failed")
            channel.send((seq, perf_counter()))
    finally:
        channel.close()
        status = nvenc.mgmd_encoder_close(encoder)
        memory.close()
        if status:
            raise RuntimeError("NVENC output could not be finalized")


if __name__ == "__main__":
    consume(*map(int, sys.argv[1:6]), *sys.argv[6:8], *map(int, sys.argv[8:]))
