"""Prepare LAD models and replay fixed-shape single-crop inference."""
import numpy as np
import torch


def batch_model(path, batch):
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    for value in (*model.graph.input, *model.graph.output):
        value.type.tensor_type.shape.dim[0].dim_value = batch
    del model.graph.value_info[:]
    shapes = {node.input[1] for node in model.graph.node if node.op_type == "Reshape"}
    shapes.update(node.input[3] for node in model.graph.node if node.op_type == "Resize")
    for value in model.graph.initializer:
        if value.name in shapes:
            dims = numpy_helper.to_array(value).copy()
            if dims[0] != 1:
                raise ValueError("Unrecognized LAD batch dimension")
            dims[0] = batch
            value.CopyFrom(numpy_helper.from_array(dims, value.name))
    onnx.checker.check_model(model)
    return model.SerializeToString()


def split_heads(path, batch=1):
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load_from_string(path) if isinstance(path, bytes) else onnx.load(str(path))
    # This exporter concatenates xy, wh and the object/class probabilities on
    # each scale. Export those inputs directly, pruning its four final Concats.
    by_output = {name: node for node in model.graph.node for name in node.output}
    final = by_output[model.graph.output[0].name]
    if final.op_type != "Concat" or len(final.input) != 3:
        raise ValueError("Unrecognized LAD detection head")
    outputs = []
    for scale, flattened in zip((40, 20, 10), final.input):
        reshape = by_output[flattened]
        head = by_output[reshape.input[0]]
        if reshape.op_type != "Reshape" or head.op_type != "Concat" or len(head.input) != 3:
            raise ValueError("Unrecognized LAD head layout")
        for name in head.input:
            outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [batch, 3, scale, scale, 2]))
    needed = {out.name for out in outputs}
    keep = []
    for node in reversed(model.graph.node):
        if needed.intersection(node.output):
            keep.append(node)
            needed.update(node.input)
    del model.graph.node[:]
    model.graph.node.extend(reversed(keep))
    initializers = [value for value in model.graph.initializer if value.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.output[:]
    model.graph.output.extend(outputs)
    return model.SerializeToString()


def combine_heads(values):
    batch = values[0].shape[0]
    heads = [torch.cat(values[i:i + 3], dim=-1).reshape(batch, -1, 6) for i in range(0, 9, 3)]
    return torch.cat(heads, dim=1)


class SingleLadGraph:
    def __init__(self, model, select):
        stream = model.enqueue_stream
        with torch.cuda.stream(stream):
            self.input = torch.zeros(model.input.shape, device=stream.device, dtype=torch.float32)
            self.binding = model.session.io_binding()
            self.binding.bind_input(model.input.name, "cuda", stream.device.index, np.float32,
                                    tuple(self.input.shape), self.input.data_ptr())
            self.outputs = []
            for meta in model.outputs:
                output = torch.empty(meta.shape, device=stream.device, dtype=torch.float32)
                self.binding.bind_output(meta.name, "cuda", stream.device.index, np.float32,
                                         tuple(output.shape), output.data_ptr())
                self.outputs.append(output)

            def infer():
                model.session.run_with_iobinding(self.binding, model.enqueue_options)
                return select(self.outputs)

            for _ in range(3):
                infer()
            stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
                self.selected = infer()

    def __call__(self, crop):
        self.input.copy_(crop)
        self.graph.replay()
        # The caller restores coordinates on the snapshot before the next replay.
        return self.selected.clone()
