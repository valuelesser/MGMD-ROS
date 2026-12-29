"""LAD mixed precision backend. ONNX describes weights/topology at setup only."""
import ctypes as C
import hashlib
import os
import weakref

import numpy as np
import onnx
from onnx import numpy_helper
import torch

from mgmd import config


P, I = C.c_void_p, C.c_int


class Input(C.Structure):
    _fields_ = [(name, P) for name in "boxes ids count status prev seq".split()] + [
        ("capacity", I), ("slots", I)]


class Batch(C.Structure):
    _fields_ = [(name, P) for name in "counts fresh reuse crops logits indices origins images".split()]


def read_model(name, digest):
    data = (config.WEIGHTS_DIR / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unsupported export: " + name)
    graph = onnx.load_from_string(data).graph
    return graph, {v.name: numpy_helper.to_array(v) for v in graph.initializer}


def upload(*arrays):
    return torch.tensor(np.concatenate([v.reshape(-1) for v in arrays]), device="cuda", dtype=torch.float32)


def invoke(fn, *args):
    status = fn(*(a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args),
                torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"{fn.__name__}: CUDA error {status}")


class Engine:
    """One ordered CUDA stream. Returned buffers remain valid until the next replay."""

    def __init__(self, library, ops, height, width, capacity=3072, slots=2, split_timing=False, precision=None):
        if min(height, width) < 320 or not 1 <= slots <= capacity <= 3072:
            raise ValueError("Unsupported frame or capacity")
        self.stream = torch.cuda.current_stream()
        self.lib = lib = C.CDLL(str(library))
        lib.prepare.argtypes = [Input, Batch, P, I, I, C.c_size_t, P, P]
        lib.convolution.argtypes = [P]*4 + [I]*8 + [P]
        self.precision = os.environ.get("MGMD_LAD_PRECISION", "fp16") if precision is None else precision
        if self.precision not in ("fp16", "fp32"):
            raise ValueError("MGMD_LAD_PRECISION must be fp16 or fp32")
        if self.precision == "fp16":
            lib.convolution_mixed.argtypes = [P]*5 + [I]*7 + [P]
        lib.transform.argtypes = [I] + [P]*4 + [I]*5 + [P]
        lib.decode.argtypes = [P]*4 + [I]*3 + [P]
        lib.finish.argtypes = [Input, Batch, P, P, P]
        lib.start_batch.argtypes = [Batch, I, P, C.c_size_t, P]
        lib.rank_batch.argtypes = [P, P, P, P, I, P]
        lib.next_batch.argtypes = [Batch, I, P, P, P]
        lib.schedule.argtypes = [Batch, P, P]
        lib.begin_capture.argtypes = [P]
        lib.end_capture.argtypes = [C.POINTER(P), P]
        lib.release_graph.argtypes = [P]
        lib.replay.argtypes = [P, P]
        self.ops, self.slots, self.capacity = ops, slots, capacity
        self.height, self.width = height, width
        _, lac = read_model("lac.onnx", "61be295046edd1c691a4decc971a18cd23105dc31dfa614112264d6a1309d1ca")
        self.lac = upload(*(lac[layer+"."+part] for layer in ("conv1","conv2","fc1","fc2","fc3")
                            for part in ("weight","bias")))
        model, params = read_model("yolov5s_GLAD-crop.onnx",
                                   "a19585acee01b4d2dda12edc45b09612f4711ab4f176aff33dd2d0bd98255f96")
        self.nodes = model.node
        self.weights, self.anchors = {}, {}
        for node in self.nodes:
            if node.op_type == "Conv":
                w, bias = (params[i] for i in node.input[1:])
                if self.precision == "fp16" and w.shape[0] != 18:
                    # Only the non-head convolutions have a fused SiLU.
                    tensors = (upload(w).half(), upload(bias))
                else:
                    tensors = (upload(w, bias),)
                self.weights[node.output[0]] = (tensors, w.shape)
            elif node.op_type == "Constant":
                value = numpy_helper.to_array(node.attribute[0].t)
                if value.ndim == 5 and value.min() > 0:
                    self.anchors[value.shape[2]] = upload(value[0, :, 0, 0, :])

        def alloc(*shape, dtype=torch.float32):
            return torch.zeros(shape, device="cuda", dtype=dtype)

        self.frame = alloc(height, width, 3, dtype=torch.uint8)
        self.inputs = [alloc(capacity, 4, dtype=torch.float64), alloc(capacity, dtype=torch.int64),
                       alloc(1, dtype=torch.int32), alloc(1, dtype=torch.int32)]
        self.prev = alloc(capacity+1, 7, dtype=torch.float64)
        self.packet = torch.zeros_like(self.prev)
        self.seq = alloc(1, dtype=torch.int64)
        self.args = Input(*(x.data_ptr() for x in self.inputs + [self.prev, self.seq]), capacity, slots)
        self.counts = alloc(6, dtype=torch.int32)
        self.crops = alloc(capacity, 3072)
        self.logits = alloc(capacity, 2)
        self.images = alloc(slots, 3, 320, 320)
        self.buffers = [self.counts, alloc(capacity, 7, dtype=torch.float64),
                        alloc(capacity, 7, dtype=torch.float64), self.crops, self.logits,
                        alloc(capacity, dtype=torch.int32), alloc(capacity, 2, dtype=torch.int32), self.images]
        self.batch = Batch(*(x.data_ptr() for x in self.buffers))
        self.raw = alloc(slots, 6300, 6)
        self.order = alloc(slots, 6300, dtype=torch.int64)
        self.selected = alloc(slots, 5)
        self.all_rows = alloc(capacity, 5)
        # Allocate and bind tensors before capture. Keep every launch argument
        # alive for the lifetime of the graph, including intermediate tensors.
        self.plan = []
        self._lad()
        self.batch_graph = self._capture(self._batch)
        self.lac_end = torch.cuda.Event(enable_timing=True) if split_timing else None
        self.graph = self._capture(self._prepare)

    def _capture(self, build):
        handle = P()
        invoke(self.lib.begin_capture)
        try:
            build()
        finally:
            invoke(self.lib.end_capture, C.byref(handle))
        weakref.finalize(self, self.lib.release_graph, handle)
        return handle

    def _lad(self):
        # The pinned graph has SiLU after every backbone Conv. The three
        # detection convolutions feed the export-specific decode kernel.
        values = {"images": self.images}
        start = 0
        for node in self.nodes:
            op, out = node.op_type, node.output[0]
            if op == "Constant" or ("/model.24/" in node.name and op != "Conv"):
                continue
            if op in ("Reshape", "Transpose", "Slice", "Sub", "Pow"):
                continue
            if node.input[0] not in values:
                continue  # tail of a decoded head
            x = values[node.input[0]]
            slots, c, h, _ = x.shape
            if op == "Conv":
                tensors, (o, channels, k, _) = self.weights[out]
                assert channels == c
                stride = next(a.ints[0] for a in node.attribute if a.name == "strides")
                side = h // stride
                y = x.new_empty(slots, o, side, side)
                args = (self.counts, x, *tensors, y, slots, c, h, o, side, k, stride)
                if len(tensors) == 2:
                    self.plan.append((self.lib.convolution_mixed, *args))
                else:
                    self.plan.append((self.lib.convolution, *args, int(o != 18)))
                if o == 18:
                    self.plan.append((self.lib.decode, self.counts, y, self.anchors[side], self.raw,
                                      slots, side, start))
                    start += 3*side*side
                    continue
            elif op in ("Sigmoid", "Mul"):
                y = x  # fused into convolution
            elif op in ("Concat", "Resize", "Add", "MaxPool"):
                side = h*2 if op == "Resize" else h
                sources = [values[i] for i in node.input] if op == "Concat" else [x]
                y = x.new_empty(slots, sum(t.shape[1] for t in sources), side, side)
                offset = 0
                for src in sources:
                    size = src.shape[1]*side*side
                    other = values[node.input[1]] if op == "Add" else None
                    self.plan.append((self.lib.transform, ("Add","Concat","Resize","MaxPool").index(op),
                                      self.counts, src, other, y, slots, size, side, y[0].numel(), offset))
                    offset += size
            else:
                raise ValueError(op)
            values[out] = y
        assert start == 6300

    def _batch(self):
        invoke(self.lib.start_batch, self.batch, self.slots, self.frame, self.frame.stride(0))
        for command in self.plan:
            invoke(*command)
        invoke(self.lib.rank_batch, self.counts, self.raw, self.order, self.selected, self.slots)
        for i in range(self.slots):
            invoke(self.ops.lib.mgmd_select_box, self.raw[i], self.order[i], 6300, .5, self.selected[i])
        invoke(self.lib.next_batch, self.batch, self.slots, self.selected, self.all_rows)

    def _classify(self):
        invoke(self.lib.prepare, self.args, self.batch, self.frame, self.width,
               self.height, self.frame.stride(0), self.lac)

    def _prepare(self):
        if self.lac_end is None:
            self._classify()
        invoke(self.lib.schedule, self.batch, self.batch_graph)

    def step(self, frame, tf, seq):
        if torch.cuda.current_stream() != self.stream or frame.shape != self.frame.shape:
            raise ValueError("Unexpected stream or frame shape")
        self.seq.fill_(seq)
        for dst, src in zip([self.frame]+self.inputs,
                            [frame, tf.boxes[:self.capacity], tf.ids[:self.capacity], tf.count, tf.status]):
            if src.device != dst.device or src.dtype != dst.dtype or src.shape != dst.shape:
                raise ValueError("Incompatible device input")
            dst.copy_(src)
        if self.lac_end is not None:
            self._classify()
            self.lac_end.record()
        invoke(self.lib.replay, self.graph)
        self.packet.zero_()
        invoke(self.lib.finish, self.args, self.batch, self.all_rows, self.packet)
        torch.where(self.counts[3] == 0, self.packet, self.prev, out=self.prev)
        return self.packet
