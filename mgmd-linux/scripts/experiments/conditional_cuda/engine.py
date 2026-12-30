"""Fixed-address buffers and isolated TensorRT contexts for conditional capture."""
import ctypes as C

import torch

P, I = C.c_void_p, C.c_int
Enqueue = C.CFUNCTYPE(I, I)
Heads = P * 9


class Buffers(C.Structure):
    _fields_ = [(name, P) for name in (
        "image boxes ids count status seq previous packet fresh reuse state tiles index origins "
        "crops logits images raw order selected results").split()] + [
        ("width", I), ("height", I), ("capacity", I)]


class Engine:
    capacity = 3072

    def __init__(self, path, pipe, profile=False):
        w, h, n = pipe.width, pipe.height, self.capacity
        self.stream = torch.cuda.current_stream()
        if (min(w, h) < 320 or not self.stream.cuda_stream or pipe.lac_threshold != .5
                or pipe.lad_threshold != .5 or not pipe.resident_ops.split_head):
            raise ValueError("Requires the fixed MGMD profile on a non-default CUDA stream")
        self.lib = C.CDLL(str(path))
        self.lib.build_modes.argtypes = [C.POINTER(P), P, Buffers, C.POINTER(Heads), Enqueue, P]
        self.lib.replay.argtypes = [P, P]
        self.lib.release.argtypes = [P]
        self.graph = P()

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(shape, device=self.stream.device, dtype=dtype)

        self.lac, self.lad = pipe.lac is not None, pipe.lad is not None
        self.frame = zeros(h, w, 3, dtype=torch.uint8) if self.lac or self.lad else None
        self.inputs = [zeros(n, 4, dtype=torch.float64), zeros(n, dtype=torch.int64),
                       zeros(1, dtype=torch.int32), zeros(1, dtype=torch.int32)]
        self.seq = zeros(1, dtype=torch.int64)
        self.prev = zeros(n+1, 7, dtype=torch.float64)
        self.packet = torch.zeros_like(self.prev)
        self.state = zeros(11, dtype=torch.int32)
        crops = zeros(64, 3, 32, 32) if self.lac else None
        images = zeros(4, 3, 320, 320) if self.lad else None
        self.models = [pipe.lac, pipe.lad]
        if self.lad:
            self.models.extend(pipe.lad_batches[i] for i in range(2, 5))
        self.contexts, self.outputs = {}, {}
        for i, model in enumerate(self.models):
            if model is None:
                continue
            x = images[:i] if i else crops
            ctx = model.engine.create_execution_context()
            if ctx is None or (not i and not ctx.set_input_shape(model.input_name, tuple(x.shape))):
                raise RuntimeError("Cannot configure TensorRT context")
            if not ctx.set_tensor_address(model.input_name, x.data_ptr()):
                raise RuntimeError("Cannot bind input")
            outputs = []
            for name, _ in model.outputs:
                y = zeros(*ctx.get_tensor_shape(name))
                if not ctx.set_tensor_address(name, y.data_ptr()):
                    raise RuntimeError("Cannot bind output")
                outputs.append(y)
            expected = [(i, 3, k, k, 2) for k in (40, 20, 10) for _ in range(3)] if i else [(64, 2)]
            if [tuple(y.shape) for y in outputs] != expected:
                raise ValueError([y.shape for y in outputs])
            self.contexts[i] = ctx
            self.outputs[i] = outputs
            for _ in range(2):
                if not ctx.execute_async_v3(self.stream.cuda_stream):
                    raise RuntimeError("TensorRT warmup failed")
        def lad_buffer(*shape, **kwargs):
            return zeros(*shape, **kwargs) if self.lad else None

        self.buffers = [self.frame, *self.inputs, self.seq, self.prev, self.packet,
                        zeros(n, 7, dtype=torch.float64), zeros(n, 7, dtype=torch.float64),
                        self.state, zeros(64, 4, dtype=torch.float64) if self.lac else None,
                        zeros(n, dtype=torch.int32), lad_buffer(n, 2, dtype=torch.int32),
                        crops, self.outputs[0][0] if self.lac else None, images,
                        lad_buffer(4, 6301, 6), lad_buffer(4, 6300, dtype=torch.int64),
                        lad_buffer(4, 5), lad_buffer(n, 5)]
        args = Buffers(*(t.data_ptr() if t is not None else None for t in self.buffers), w, h, n)
        heads = (Heads * 4)()
        if self.lad:
            for i in range(4):
                heads[i] = Heads(*(t.data_ptr() for t in self.outputs[i+1]))
        self.stream.synchronize()

        @Enqueue
        def enqueue(i):
            try:
                return int(self.contexts[i].execute_async_v3(self.stream.cuda_stream))
            except Exception as exc:
                print("TensorRT capture failed", exc, flush=True)
                return 0

        self.classified = None
        if profile and self.lac and self.lad:
            self.classified = torch.cuda.Event(enable_timing=True)
            self.classified.record(self.stream)
        rc = self.lib.build_modes(C.byref(self.graph), self.stream.cuda_stream, args, heads, enqueue,
                                  self.classified.cuda_event if self.classified is not None else None)
        if rc:
            raise RuntimeError(f"Conditional graph capture failed: {rc}")

    def step(self, frame, tf, seq):
        if not self.graph or self.stream != torch.cuda.current_stream():
            raise RuntimeError("Expected the original CUDA stream and a live graph")
        self.seq.fill_(seq)
        for dst, src in zip([self.frame]+self.inputs, [
                frame, tf.boxes[:self.capacity], tf.ids[:self.capacity], tf.count, tf.status]):
            if dst is None:
                continue
            if dst.shape != src.shape or dst.device != src.device or dst.dtype != src.dtype:
                raise ValueError("Unexpected tracker or frame format")
            dst.copy_(src)
        rc = self.lib.replay(self.graph, self.stream.cuda_stream)
        if rc:
            raise RuntimeError(f"Conditional replay failed: {rc}")
        return self.packet

    def close(self):
        if self.graph:
            self.stream.synchronize()
            if self.lib.release(self.graph):
                raise RuntimeError("Graph destruction failed")
            self.graph = P()
