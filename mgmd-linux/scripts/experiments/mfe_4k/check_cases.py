"""Same-input comparisons. Only valid output slots are part of the public contract."""
import json
import cv2
import mfe_experiment as exp
from mgmd_onnx.cuda_mfe import CudaMfe
from mgmd_onnx.cuda_motion import CudaMotion
from types import SimpleNamespace
import torch
from mgmd.mfe import MFEConfig
from mgmd_onnx.cuda_buf_ccl import BufCcl
from mgmd_onnx.resident_ops import ResidentOps
from mfe_experiment import boxes, ROOT, pack

cfg = MFEConfig().apply_recommended()
cfg.min_area = 60
ops = ResidentOps(str(ROOT / "project/lib/mgmd-all-in-gpu.so"))
torch.manual_seed(123)
noop = lambda name: None


def canonical(buf):
    # Empty tiles have a self parent in both implementations. Comparing all
    # tile roots implies identical labels for every pixel of the same mask.
    p = buf.parents.flatten().long()
    while True:
        q = p[p]
        if torch.equal(p, q):
            return p
        p = q


def check(mask, capacity=7, levels=(1, 2, 3)):
    h, w = mask.shape
    buf = BufCcl(str(ROOT / "project/lib/mgmd-buf-ccl.so"), w, h, torch.cuda.current_stream())
    self = SimpleNamespace(buf_ccl=buf, cfg=cfg, resident_regions=(ops, capacity))
    ref = buf.region_stats(mask, noop)
    labels = canonical(buf)
    targets = ops.select_regions(ref, cfg, capacity, pixels=h*w)
    roots = torch.where(ref[:, 0] > 0)[0]
    for level in levels:
        debug = []
        data = mask if level < 3 else pack(mask)
        output = boxes(self, data, noop, level, debug)
        assert torch.equal(canonical(buf), labels)
        stat, ids = debug[0]
        if ids is None:
            assert torch.equal(stat, ref)
        else:
            assert torch.equal(ids.long().sort().values, roots)
            assert torch.equal(stat[roots], ref[roots])
        assert torch.equal(targets[2], output[2])
        n = min(int(targets[2]), capacity)
        assert all(torch.equal(a[:n], b[:n]) for a, b in zip(targets[:2], output[:2]))
    return len(roots), int(targets[2])


def unpack(data, w):
    k = torch.arange(32, device="cuda", dtype=torch.int32)
    return ((data[..., None] >> k) & 1).flatten(1)[:, :w].bool()


library = str(ROOT / "project/lib/mgmd-mfe-motion.so")
motion = CudaMotion(library)


def compare(a, b):
    h, w = a[0].shape
    ref = motion.mask(*a, cfg) | motion.mask(*b, cfg)
    data = exp.dual_mask((a[0], a[1].sum()), (b[0], b[1].sum()), cfg.threshold)
    assert torch.equal(unpack(data, w), ref)
    assert torch.equal(pack(ref), data)
    exp.call(exp.motion_lib().packed_morph, data, torch.empty_like(data), w, h)
    expected = motion.morph(ref, 3, 1, 3)
    assert torch.equal(unpack(data, w), expected)
    return expected.byte()


def real(clip, extra):
    cap = cv2.VideoCapture(f"/tmp/mgmd-ard-30-phantom{clip}.mp4")
    mfe = CudaMfe(cfg, 3840, 2160, warp_backend="opencv", warp_diff_library=library,
                  gray_library=str(ROOT / "project/lib/mgmd-mfe-gray.so"))
    result = dict(windows=0, regions=0, candidates=0, directions=0, score_changed=0,
                  solve_changed=0, solve_max_abs=0.)
    frames = []
    centers = set(range(2, 14)) | extra
    result["centers"] = sorted(centers)
    needed = {c+k for c in centers for k in (-1, 0, 1)}
    for i in range(1, max(centers)+2):
        assert cap.grab()
        if i not in needed:
            continue
        ok, frame = cap.retrieve()
        assert ok
        frames.append(mfe.to_gray(torch.as_tensor(frame, device="cuda")))
        frames = frames[-3:]
        if i-1 not in centers:
            continue
        diffs = []
        for source in (frames[0], frames[2]):
            ref, tracked, status = mfe._estimate(source, frames[1], noop)
            t, s = mfe._tensor(tracked, "<f4", 2), mfe._tensor(status, "|u1")
            for custom, name in [(False, "score"), (True, "solve")]:
                other = exp.homography(mfe, t, s, custom)
                result[name+"_changed"] += int(not torch.equal(ref, other))
                if custom:
                    result["solve_max_abs"] = max(result["solve_max_abs"], (ref-other).abs().max().item())
            result["directions"] += 1
            diffs.append(motion.difference(source, frames[1], ref, True))
        mask = compare(*diffs)
        roots, count = check(mask, capacity=3072)
        result["windows"] += 1
        result["regions"] += roots
        result["candidates"] += count
    assert result["windows"] == len(centers)
    cap.release()
    return result


if __name__ == "__main__":
    exp.load_solver()
    torch.cuda.set_stream(torch.cuda.Stream())
    # Verify the optional solver against known solutions, including row swaps.
    a = torch.randn((256, 8, 8), device="cuda", dtype=torch.double)
    b = torch.randn((256, 8, 1), device="cuda", dtype=torch.double)
    a[0].zero_()
    a[1] = torch.eye(8, device="cuda").flip(0)
    x = torch.empty_like(b)
    info = torch.empty(256, device="cuda", dtype=torch.int32)
    exp.call(exp.solver.solve, a, b, x, info, len(a))
    assert info[0] != 0 and (info[1:] == 0).all()
    residual = ((a[1:] @ x[1:]) - b[1:]).abs().max().item()
    assert residual < 1e-9
    results = []
    for h, w in [(1, 1), (5, 31), (9, 32), (17, 33), (97, 129), (2160, 3840)]:
        for rate in (0, .01, .12, .5, 1):
            results.append(check((torch.rand((h, w), device="cuda") < rate).byte()))
    a = torch.zeros((160, 160), device="cuda", dtype=torch.uint8)
    for x in range(0, 150, 15):
        a[:6, x:x+10] = 1
    results.append(check(a))
    assert results[-1][1] == 10
    synthetic = 0
    for w in (1, 2, 31, 32, 33, 63, 64, 65, 127, 1025, 3839):
        for h in (1, 9, 63):
            diffs = []
            for _ in range(2):
                delta = torch.randint(0, 512, (h, w), dtype=torch.int16, device="cuda")
                diffs.append((delta, (delta & 255).sum().reshape(1).int()))
            compare(*diffs)
            data = pack(delta > 80)
            exp.call(exp.motion_lib().packed_morph, data, torch.empty_like(data), w, h)
            assert torch.equal(unpack(data, w), motion.morph(delta > 80, 3, 1, 3))
            synthetic += 1
    clips = {}
    for c in ("08", "30", "58", "63", "70"):
        ref, edge = [json.loads((ROOT / "logs" / f"full-{v}-{c}.json").read_text())
                     for v in ("tf", "edge")]
        clips[c] = real(c, {a[0] for a, b in zip(ref, edge) if a != b})
    print(json.dumps(dict(solve_max_residual=residual, mask_cases=results, motion_cases=synthetic, same_input=clips), indent=2))
