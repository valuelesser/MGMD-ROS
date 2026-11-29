"""Compare baseline and optimized MFE on the fixed 1080p acceptance windows."""

import argparse
from collections import deque
import torch
from mgmd.mfe import MFEConfig
from mgmd_onnx.cuda_mfe import CudaMfe, FusedGray, bgr_to_gray
from mgmd_onnx.cuda_opencv_decoder import OpenCvCudaDecoder
from mgmd_onnx.cuda_buf_ccl import BufCcl
from mgmd_onnx.resident_ops import ResidentOps

def verify(args):
    gray_lib = args.gray_library
    resident = ResidentOps(args.resident_library, True)
    padded = torch.randint(0, 256, (37, 77, 3), dtype=torch.uint8, device="cuda")[:, 4:53]
    assert torch.equal(FusedGray(gray_lib)(padded), bgr_to_gray(padded))
    pipes = [CudaMfe(MFEConfig().apply_recommended(), 1920, 1080, warp_backend="opencv",
                     ransac_graph=opt, gray_library=gray_lib if opt else "") for opt in (False, True)]
    masks = [None, None]
    def capture_mask(index, original):
        def wrapped(mask, stamp):
            masks[index] = mask
            return original(mask, stamp)
        return wrapped
    for i, mfe in enumerate(pipes):
        mfe.buf_ccl = BufCcl(args.ccl_library, 1920, 1080, mfe.stream)
        mfe.resident_regions = resident, 512
        mfe._boxes = capture_mask(i, mfe._boxes)
    for video in (30, 70, 76):
        frames = deque(maxlen=3)
        with OpenCvCudaDecoder(f"{args.video_dir}/phantom{video}.mp4", 25 if video == 30 else 0) as decoder:
            for seq in range(42):
                frames.append(decoder.read().image)
                if len(frames) < 3:
                    continue
                ids = (seq - 2, seq - 1, seq)
                old = pipes[0].candidates(*frames, frame_ids=ids)
                new = pipes[1].candidates(*frames, frame_ids=ids)
                assert torch.equal(masks[0], masks[1]), (video, seq, "mask")
                assert all(torch.equal(a, b) for a, b in zip(old, new)), (video, seq, "candidates")
                assert all(torch.equal(pipes[0]._gray_cache[i], pipes[1]._gray_cache[i]) for i in ids)
        for mfe in pipes:
            mfe.clear_gray_cache()
        print(f"IDENTICAL phantom{video}: 40 windows (gray, mask, boxes, scores, count)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gray-library", required=True)
    parser.add_argument("--resident-library", required=True)
    parser.add_argument("--ccl-library", default="/tmp/mgmd-buf-ccl.so")
    parser.add_argument("--video-dir", default="/data/videos")
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        verify(parser.parse_args())
