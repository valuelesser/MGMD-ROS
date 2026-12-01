"""CUDA stages for the experimental ROS file playback path."""

from threading import Lock

import torch
from torch.nn.functional import grid_sample

from mgmd import config
from mgmd.lad import _inject_syspath, yolov5_dir
from mgmd.mfe import MFEConfig
from mgmd_onnx.cuda_mfe import CudaMfe
from mgmd_onnx.cuda_models import CudaModel
from mgmd_onnx.resident_lad import SingleLadGraph, batch_model, combine_heads, split_heads
from mgmd_onnx.cuda_tf import CudaTf


def cuda_model(path, stream=None, default_stream_lock=None, enqueue_only=False):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    provider = "CUDAExecutionProvider"
    if stream is not None:
        provider = (provider, {"device_id": stream.device.index,
                               "user_compute_stream": str(stream.cuda_stream)})
    session = ort.InferenceSession(path if isinstance(path, bytes) else str(path), options, providers=[provider])
    session.disable_fallback()
    run_options = None
    if enqueue_only:
        run_options = ort.RunOptions()
        run_options.add_run_config_entry("disable_synchronize_execution_providers", "1")
    return CudaModel(session, default_stream_lock, run_options)


class CudaPipeline:
    def __init__(self, library, width, height, lac_threshold=.5, lad_threshold=.5,
                 warp_backend="torch", mfe_stream=None, model_stream=None,
                 async_lad=False, tracker=None, shared_lock=None, enable_lac=True, enable_lad=True,
                 resident_ops=None, ransac_graph=False, gray_library="",
                 morphology_library="", warp_diff_library="", lad_batch=False, lad_graph=False):
        if (lad_batch or lad_graph) and not (resident_ops and model_stream and async_lad and enable_lad):
            raise ValueError("LAD batching and graph replay require enabled GPU-resident LAD")
        # OpenCV CCL uses the default stream and cannot run during ORT capture.
        default_stream_lock = shared_lock
        if default_stream_lock is None and mfe_stream is not None and model_stream is not None:
            default_stream_lock = Lock()
        with torch.cuda.stream(mfe_stream):
            self.mfe = CudaMfe(MFEConfig().apply_recommended(), width, height,
                               warp_backend=warp_backend, default_stream_lock=default_stream_lock,
                               ransac_graph=ransac_graph, gray_library=gray_library,
                               morphology_library=morphology_library, warp_diff_library=warp_diff_library)
        self.tf = CudaTf(library) if tracker is None else tracker
        self.lac = self.lad = None
        self.lad_batches = {}
        self.lad_graph = None
        if enable_lac:
            self.lac = cuda_model(config.WEIGHTS_DIR / "lac.onnx", model_stream, default_stream_lock,
                                  enqueue_only=async_lad)
            self.lac_axis = (torch.arange(32, device="cuda") + .5) / 32
        if enable_lad:
            lad_path = config.WEIGHTS_DIR / "yolov5s_GLAD-crop.onnx"
            self.lad = cuda_model(split_heads(lad_path) if resident_ops and resident_ops.split_head else lad_path,
                                  model_stream, default_stream_lock, enqueue_only=async_lad)
            _inject_syspath(yolov5_dir())
            self.lad_axis = torch.arange(320, device="cuda")
        self.resident_ops = resident_ops
        if resident_ops:
            self.image_bounds = torch.tensor((width, height), dtype=torch.float64, device="cuda")
            for model in (self.lac, self.lad):
                if model:
                    model.enqueue_stream = model_stream
        self.lac_threshold = lac_threshold
        self.lad_threshold = lad_threshold
        self.width, self.height = width, height
        if lad_batch:
            for size in (2, 3, 4):
                model = batch_model(lad_path, size)
                if resident_ops.split_head:
                    model = split_heads(model, size)
                session = cuda_model(model, model_stream, default_stream_lock, enqueue_only=True)
                session.enqueue_stream = model_stream
                self.lad_batches[size] = session
            # The initial video windows may contain no example of a given batch size.
            with torch.cuda.stream(model_stream):
                for size, session in self.lad_batches.items():
                    inputs = torch.zeros((size, 3, 320, 320), device=model_stream.device)
                    self._select_lad(session.run(inputs))
                model_stream.synchronize()
        if lad_graph:
            self.lad_graph = SingleLadGraph(self.lad, self._select_lad)

    def _classify(self, image, boxes):
        lo = (boxes[:, :2].trunc() - 2).clamp_min(0).float()
        hi = torch.minimum(boxes[:, 2:].round() + 2,
                           self.image_bounds if self.resident_ops else boxes.new_tensor((self.width, self.height))).float()
        size = (hi - lo).clamp_min(1)
        sample = lo[:, None, :] + self.lac_axis[None, :, None] * size[:, None, :] - .5
        sample = torch.maximum(lo[:, None, :], torch.minimum(sample, hi[:, None, :] - 1))
        grid_x = ((2 * sample[:, :, 0] + 1) / self.width - 1)[:, None, :].expand(-1, 32, -1)
        grid_y = ((2 * sample[:, :, 1] + 1) / self.height - 1)[:, :, None].expand(-1, -1, 32)
        grid = torch.stack((grid_x, grid_y), dim=-1)
        crops = grid_sample(image.expand(len(boxes), -1, -1, -1), grid,
                            align_corners=False, padding_mode="border")
        inputs = crops.round().div_(255).contiguous()
        return self.lac.run(inputs)[0].double().softmax(dim=1)[:, 1]

    def _refine(self, image, box):
        from utils.general import non_max_suppression

        center = (box[:2] + box[2:]) * .5
        x = (center[0] - 160).round().long().clamp(0, self.width - 320)
        y = (center[1] - 160).round().long().clamp(0, self.height - 320)
        crop = image[:, :, y + self.lad_axis[:, None], x + self.lad_axis[None, :]]
        inputs = crop.div(255).contiguous()
        if self.resident_ops:
            selected = self.lad_graph(inputs) if self.lad_graph else self._select_lad(self.lad.run(inputs))
            selected[:, :4] += torch.stack((x, y, x, y))
            return selected
        values = self.lad.run(inputs)
        det = non_max_suppression(values[0], self.lad_threshold, .45)[0]
        if det.shape[0] == 0:
            return det.new_empty((0, 5))
        coords = det[:, :4].round().clamp(0, 320)
        centers = (coords[:, :2] + coords[:, 2:]) * .5
        nearest = (centers - 160).square().sum(dim=1).argmin().reshape(1)
        coords = coords.index_select(0, nearest) + torch.stack((x, y, x, y))
        return torch.cat((coords, det.index_select(0, nearest)[:, 4:5]), dim=1)

    def _select_lad(self, values):
        raw = combine_heads(values) if self.resident_ops.split_head else values[0]
        if len(raw) == 1:
            return self.resident_ops.select_box(raw, self.lad_threshold)
        return torch.cat([self.resident_ops.select_box(row[None], self.lad_threshold) for row in raw])

    def _refine_batch(self, image, boxes, model):
        centers = (boxes[:, :2] + boxes[:, 2:]) * .5
        x, y = (centers - 160).round().long().unbind(dim=1)
        x = x.clamp(0, self.width - 320)
        y = y.clamp(0, self.height - 320)
        crops = image[0][:, y[:, None, None] + self.lad_axis[None, :, None],
                         x[:, None, None] + self.lad_axis[None, None, :]]
        inputs = crops.permute(1, 0, 2, 3).div_(255).contiguous()
        selected = self._select_lad(model.run(inputs))
        selected[:, :4] += torch.stack((x, y, x, y), dim=1)
        return selected

    def step(self, previous, center, following, seq, mfe_profile=None, *, frame_ids=None):
        timing = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        timing[0].record()
        boxes, scores = self.mfe.candidates(previous, center, following, mfe_profile,
                                           frame_ids=frame_ids)
        timing[1].record()
        return self.finish(center, boxes, scores, seq, timing)

    def finish(self, center, boxes, scores, seq, timing=None):
        image, tracks, ids, status = self.track_classify(center, boxes, scores, seq, timing)
        output = self.refine_tracks(image, tracks, ids)
        if timing:
            timing[4].record()
        return output, status, len(boxes), timing

    def track_classify(self, center, boxes, scores, seq, timing=None):
        tracks, ids, status = self.track(boxes, scores, seq)
        if timing:
            timing[2].record()
        image, tracks, ids = self.classify_tracks(center, tracks, ids)
        if timing:
            timing[3].record()
        return image, tracks, ids, status

    def track(self, boxes, scores, seq, count=None):
        result = self.tf.step(boxes, scores, seq, count)
        rows = torch.arange(result.boxes.shape[0], device=boxes.device)
        valid = rows < result.count
        if self.resident_ops:
            indices = valid.nonzero().flatten()
            return result.boxes.index_select(0, indices), result.ids.index_select(0, indices), result.status
        return result.boxes[valid], result.ids[valid], result.status

    @staticmethod
    def model_image(center):
        return center.permute(2, 0, 1).flip(0).unsqueeze(0).float()

    def classify_tracks(self, center, tracks, ids):
        image = self.model_image(center)
        tracks, ids, _ = self.select_lac(image, tracks, ids)
        return image, tracks, ids

    def select_lac(self, image, tracks, ids):
        if tracks.shape[0]:
            scores = self._classify(image, tracks)
            selected = scores >= self.lac_threshold
            if self.resident_ops:
                indices = selected.nonzero().flatten()
                return (tracks.index_select(0, indices), ids.index_select(0, indices),
                        scores.index_select(0, indices) if self.lad is None else None)
            return tracks[selected], ids[selected], scores[selected] if self.lad is None else None
        return tracks, ids, tracks.new_empty((0,))

    def refine_tracks(self, image, tracks, ids):
        if self.lad_batches and len(tracks) >= 2:
            outputs = []
            for start in range(0, len(tracks), 4):
                boxes = tracks[start:start + 4]
                model = self.lad_batches.get(len(boxes))
                outputs.append(self._refine_batch(image, boxes, model) if model else self._refine(image, boxes[0]))
            rows = torch.cat((torch.cat(outputs), ids[:, None]), dim=1)
            return rows[rows[:, 4] > 0]
        detections = []
        for track, track_id in zip(tracks.unbind(), ids.unbind()):
            box = self._refine(image, track)
            if box.shape[0]:
                detections.append(torch.cat((box, track_id.reshape(1, 1)), dim=1))
        if self.resident_ops and detections:
            rows = torch.cat(detections)
            return rows[rows[:, 4] > 0]
        return torch.cat(detections) if detections else tracks.new_empty((0, 6))
