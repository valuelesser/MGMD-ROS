#!/usr/bin/env python3
"""Compare LAD inference backends in a single-lane ROS replay experiment."""

import hashlib
import json
import os
from functools import partial
from pathlib import Path

import torch

from mgmd_onnx import cuda_pipeline


class TensorRtModel:
    def __init__(self, onnx_bytes, stream, lac=False):
        import onnx
        import tensorrt_bindings as trt

        if trt.__version__ != "10.7.0":
            raise RuntimeError(f"Expected TensorRT 10.7.0, found {trt.__version__}")
        self.stream = stream
        self.logger = trt.Logger(trt.Logger.WARNING)
        model_id = hashlib.sha256(onnx_bytes).hexdigest()
        engine_path = Path(os.environ["LAD_TRT_ENGINE_DIR"]) / f"fp16-o1-{model_id}.plan"
        if not engine_path.exists():
            builder = trt.Builder(self.logger)
            network = builder.create_network()
            parser = trt.OnnxParser(network, self.logger)
            if not parser.parse(onnx_bytes):
                raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            config = builder.create_builder_config()
            config.set_flag(trt.BuilderFlag.FP16)
            config.builder_optimization_level = 1
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)
            if lac:
                profile = builder.create_optimization_profile()
                profile.set_shape(network.get_input(0).name, (1, 3, 32, 32),
                                  (320, 3, 32, 32), (3072, 3, 32, 32))
                config.add_optimization_profile(profile)
            print(f"Building TensorRT plan for {network.get_input(0).shape}", flush=True)
            plan = builder.build_serialized_network(network, config)
            if plan is None:
                raise RuntimeError("TensorRT LAD engine build failed")
            tmp = engine_path.with_suffix(".tmp")
            tmp.write_bytes(bytes(plan))
            tmp.replace(engine_path)

        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not load {engine_path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"TensorRT could not create an execution context for {engine_path}")
        graph = onnx.load_model_from_string(onnx_bytes).graph
        self.input_name = graph.input[0].name
        self.outputs = [(output.name, tuple(self.engine.get_tensor_shape(output.name)))
                        for output in graph.output]
        self.input_shape = tuple(self.engine.get_tensor_shape(self.input_name))
        self.lac = lac
        name = "LAC" if lac else "LAD"
        print(f"{name} TensorRT {trt.__version__} FP16 batch={self.input_shape[0]} plan={model_id}", flush=True)

    def run(self, image):
        if self.lac and not self.context.set_input_shape(self.input_name, tuple(image.shape)):
            raise RuntimeError(f"Invalid LAC input shape {image.shape}")
        self.context.set_tensor_address(self.input_name, image.data_ptr())
        outputs = []
        for name, shape in self.outputs:
            if self.lac:
                shape = tuple(self.context.get_tensor_shape(name))
            output = torch.zeros(shape, device=image.device, dtype=torch.float32)
            self.context.set_tensor_address(name, output.data_ptr())
            outputs.append(output)
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT LAD enqueue failed")
        return outputs


class TensorRtLadGraph:
    def __init__(self, model, select):
        stream = model.enqueue_stream
        with torch.cuda.stream(stream):
            self.input = torch.zeros(model.input_shape, device=stream.device)
            for _ in range(3):
                select(model.run(self.input))
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
                self.selected = select(model.run(self.input))

    def __call__(self, crop):
        self.input.copy_(crop)
        self.graph.replay()
        return self.selected.clone()


def configure_replay(backend, variant, min_area, *, node=None):
    from mgmd.mfe import MFEConfig
    from mgmd_onnx import cuda_parity

    cuda_parity.CudaTf = partial(cuda_parity.CudaTf, track_capacity=12288, det_capacity=3072)
    recommended = MFEConfig.apply_recommended

    def scaled(config):
        config = recommended(config)
        config.min_area = min_area
        return config

    MFEConfig.apply_recommended = scaled
    print(f"LAD benchmark backend={backend} candidate_min_area={min_area}", flush=True)
    print(f"Replay variant={variant}", flush=True)
    if variant in ("crop", "tf", "mfe"):
        from multi_ops import install
        install(variant)
        if os.getenv("MFE_CASE"):
            import mfe_experiment
            mfe_experiment.install()
    if backend == "trt":
        original = cuda_pipeline.cuda_model

        def make_model(path, stream=None, default_stream_lock=None, enqueue_only=False):
            # The experiment uses split heads, so only LAD passes serialized ONNX.
            if isinstance(path, bytes):
                return TensorRtModel(path, stream)
            if variant != "base" and Path(path).name == "lac.onnx":
                return TensorRtModel(Path(path).read_bytes(), stream, lac=True)
            return original(path, stream, default_stream_lock, enqueue_only)

        cuda_pipeline.cuda_model = make_model
        cuda_pipeline.SingleLadGraph = TensorRtLadGraph
    elif backend != "ort":
        raise ValueError(f"Unknown LAD backend: {backend}")
    if node is not None and os.getenv("MGMD_CONDITIONAL_GRAPH"):
        if (backend, variant) != ("trt", "tf"):
            raise ValueError("Conditional replay requires the TensorRT TF profile")
        from scripts.experiments.conditional_cuda.ros_lane import ConditionalLane
        node.ParityPipeline = ConditionalLane


def main():
    import cuda_pipeline_node as node

    configure_replay(os.environ["LAD_BENCH_BACKEND"], os.environ.get("MULTI_VARIANT", "base"),
                     min_area=60, node=node)
    original_build = node.build_detection_array
    rows = []

    def capture(header, width, height, boxes, scores, *args, **kwargs):
        msg = original_build(header, width, height, boxes, scores, *args, **kwargs)
        rows.append([header.seq + 1, width, height, list(boxes)])
        return msg

    node.build_detection_array = capture
    node.main()
    Path(os.environ["LAD_BENCH_DETECTIONS"]).write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
