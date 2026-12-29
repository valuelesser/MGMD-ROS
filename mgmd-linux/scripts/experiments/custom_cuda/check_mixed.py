"""Check every LAD WMMA layer against independently rounded PyTorch convolutions."""
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from engine import Engine, invoke
from mgmd_onnx.resident_ops import ResidentOps


@torch.inference_mode()
def check(lib):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261229)
    ops = ResidentOps(str(lib/"mgmd-all-in-gpu.so"), True)
    engine = Engine(lib/"mgmd-custom-cuda.so", ops, 1080, 1920)
    assert engine.precision == "fp16"
    max_error, layers, heads = 0., 0, 0
    shapes = set()
    for command in engine.plan:
        if command[0] == engine.lib.convolution:
            heads += 1
            assert command[-1] == 0 and command[8] == 18
        if command[0] != engine.lib.convolution_mixed:
            continue
        _, counts, x, w, bias, y, slots, c, h, o, side, k, stride = command
        layers += 1
        shapes.add((c, h, o, k, stride))
        assert w.dtype == torch.float16 and bias.dtype == torch.float32
        x.normal_()
        ref = F.silu(F.conv2d(x.half().float(), w.float().view(o,c,k,k), bias,
                              stride=stride, padding=(k-1)//2))
        for active in (0, 1, slots):
            counts.zero_()
            counts[1] = active
            y.fill_(float("nan"))
            invoke(*command)
            assert y[active:].isnan().all()
            if active:
                torch.testing.assert_close(y[:active], ref[:active], rtol=1e-4, atol=1e-4)
                max_error = max(max_error, float((y[:active]-ref[:active]).abs().max()))
    assert heads == 3 and layers and layers+heads == len(engine.weights)
    return dict(mixed_layers=layers, fp32_heads=heads, distinct_shapes=len(shapes),
                max_abs_error=max_error, active_cases=[0,1,slots], seed=20261229)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with torch.cuda.stream(torch.cuda.Stream()):
        print(json.dumps(check(Path(sys.argv[1])),indent=2))
