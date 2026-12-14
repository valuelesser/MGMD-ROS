"""Opt-in crop and half-resolution motion estimators for the single-lane benchmark."""
import ctypes as C
from pathlib import Path

import torch
from mgmd_onnx.cuda_pipeline import CudaPipeline
from mgmd_onnx.cuda_mfe import CudaMfe


def install(variant):
    lib = C.CDLL(str(Path(__file__).with_name("crop.so")))
    lib.crop.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_size_t, C.c_void_p,
                         C.c_int, C.c_int, C.c_bool, C.c_void_p, C.c_void_p]

    def classify(self, image, boxes):
        if image.dtype != torch.uint8 or image.stride()[1:] != (3, 1):
            raise ValueError("Expected packed BGR8 input")
        if boxes.dtype not in (torch.float32, torch.float64) or boxes.stride(1) != 1:
            raise ValueError("Expected contiguous box coordinates")
        inputs = torch.empty((len(boxes), 3, 32, 32), device=image.device)
        status = lib.crop(image.data_ptr(), self.width, self.height, image.stride(0),
                          boxes.data_ptr(), len(boxes), boxes.stride(0), boxes.dtype == torch.float64,
                          inputs.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"LAC crop failed: {status}")
        return self.lac.run(inputs)[0].double().softmax(dim=1)[:, 1]

    def refine(self, image, boxes, model):
        centers = (boxes[:, :2] + boxes[:, 2:]) * .5
        x, y = (centers - 160).round().long().unbind(dim=1)
        x = x.clamp(0, self.width - 320)
        y = y.clamp(0, self.height - 320)
        crops = image[y[:, None, None] + self.lad_axis[None, :, None],
                      x[:, None, None] + self.lad_axis[None, None, :]]
        inputs = crops.flip(-1).permute(0, 3, 1, 2).float().div_(255).contiguous()
        if len(boxes) == 1 and self.lad_graph:
            selected = self.lad_graph(inputs)
        else:
            selected = self._select_lad(model.run(inputs))
        selected[:, :4] += torch.stack((x, y, x, y), dim=1)
        return selected

    def single(self, image, box):
        return refine(self, image, box[None], self.lad)

    CudaPipeline.model_image = staticmethod(lambda center: center)
    CudaPipeline._classify = classify
    CudaPipeline._refine = single
    CudaPipeline._refine_batch = refine
    if variant == "mfe":
        CudaMfe._estimate = estimate_half


def estimate_half(self, source, center, stamp):
    cv = self.cv
    while self._lk_owners and self._lk_owners[0][0].query():
        self._lk_owners.popleft()
    # Keep RANSAC's static input points and inlier threshold in full-size coordinates.
    points = (self.points + .5) * .5 - .5
    small = [torch.nn.functional.avg_pool2d(frame[None, None].float(), 2)
             .round().byte()[0, 0] for frame in (source, center)]
    tracked, status, error = self.lk.calc(
        self._mat(small[0], cv.CV_8UC1), self._mat(small[1], cv.CV_8UC1),
        self._mat(points, cv.CV_32FC2), None, stream=self.cv_stream)
    stamp("LK")
    try:
        restored = (self._tensor(tracked, "<f4", 2) + .5) * 2 - .5
        h = self.fit_homography(restored, self._tensor(status, "|u1"))
    finally:
        consumed = torch.cuda.Event()
        consumed.record(self.stream)
        self._lk_owners.append((consumed, tracked, status, error, points, small))
    stamp("RANSAC")
    return h, tracked, status
