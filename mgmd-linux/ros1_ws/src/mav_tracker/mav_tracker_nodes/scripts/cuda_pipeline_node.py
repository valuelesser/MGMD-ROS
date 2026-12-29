#!/usr/bin/env python3
"""Publish detections and an optional preview from the GPU file pipeline."""

from collections import defaultdict, deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
from statistics import mean
import time

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import Image
from std_msgs.msg import Header
import torch

from detector_node import build_detection_array
from mav_tracker_msgs.msg import DetectionArray
from mgmd_onnx.cuda_frames import CudaDecoder
from mgmd_onnx.cuda_pipeline import CudaPipeline
from mgmd_onnx.cuda_parity import SKIPPED_WINDOW, ParityPipeline


STAGES = ("MFE", "TF", "LAC", "LAD")
MFE_HUD_GROUPS = (
    (("gray", "Gray"), ("LK", "LK"), ("RANSAC", "RANSAC"), ("warp", "Warp")),
    (("threshold_median", "Diff/threshold/median"), ("morphology", "Morph"),
     ("CCL", "CCL"), ("region_stats", "Region stats")),
)


def ready_windows(decoder, first, limit, started, rate, realtime, profile, counts, wall_bins, prefetched,
                  preview_skipped=False, source_times=None):
    frames = deque((first,), maxlen=3)
    while not rospy.is_shutdown() and (limit == 0 or counts["read"] < limit):
        input_started = time.perf_counter()
        if prefetched:
            frame = prefetched.popleft()
        else:
            frame = decoder.read(wall_bins)
        if frame is None:
            break
        frame.input_started = input_started
        frame.input_read = time.perf_counter()
        counts["read"] += 1
        frames.append(frame)
        if len(frames) < 3:
            continue
        if realtime:
            now = time.perf_counter()
            if source_times is None:
                due = frame.seq / rate
                deadline = (frame.seq + 1) / rate
            else:
                # The three-frame detector presents the middle frame, one behind the decoder.
                due = source_times[frame.seq - 1]
                deadline = source_times[frame.seq]
            if now >= started + deadline:
                counts["skipped"] += 1
                if preview_skipped:
                    yield tuple(frames), SKIPPED_WINDOW, None
                continue
            delay = started + due - now
            if delay > 0:
                time.sleep(delay)
                if wall_bins is not None:
                    wall_bins["source_sleep"] += time.perf_counter() - now
        marks = [] if profile else None
        frame.window_admitted = time.perf_counter()
        yield tuple(frames), None, marks


def preview_image(frame, boxes):
    image = frame.clone()
    height, width = frame.shape[:2]
    x = torch.arange(width, device=frame.device)[None, :]
    y = torch.arange(height, device=frame.device)[:, None]
    color = torch.tensor((0, 255, 0), device=frame.device, dtype=frame.dtype)
    for box in boxes:
        x1, y1, x2, y2 = box[:4]
        within_x = (x >= x1) & (x <= x2)
        within_y = (y >= y1) & (y <= y2)
        border = (within_x & (((y - y1).abs() <= 1) | ((y - y2).abs() <= 1))
                  | within_y & (((x - x1).abs() <= 1) | ((x - x2).abs() <= 1)))
        image = torch.where(border[:, :, None], color, image)
    return image


def detection_hud(recent, started, now):
    """Count completed detections in the last second, including empty results."""
    if now - started < 1.0:
        return "Detect FPS: --"
    completed = sum(timestamp > now - 1.0 for timestamp, _, _ in recent)
    return f"Detect FPS: {completed}"


def hud_lines(playback, processed, skipped, recent, now):
    fps = (len(recent) - 1) / max(now - recent[0][0], 1e-6)
    stage = [mean(samples) for samples in zip(*(row[1] for row in recent))]
    slowest = int(np.argmax(stage))
    text = [
        f"Processing {fps:.1f} FPS   {playback}   Processed {processed}   Skipped {skipped}",
        "Mean (~2 s): " + "   ".join(f"{name} {ms:.1f} ms" for name, ms in zip(STAGES, stage))
        + f"   |   Slowest: {STAGES[slowest]}",
    ]
    if recent[-1][2]:
        for group in MFE_HUD_GROUPS:
            text.append("   ".join(
                f"{label} {mean(row[2][key] for row in recent if key in row[2]):.1f} ms"
                for key, label in group if key in recent[-1][2]))
    return text


def add_hud(image, text):
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, .68
    for index, line in enumerate(text):
        origin = (14, 30 + index * 28)
        cv2.putText(image, line, origin, font, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(image, line, origin, font, scale, (255, 255, 255), 2, cv2.LINE_AA)


def main():
    rospy.init_node("cuda_pipeline")
    if not torch.cuda.is_available():
        raise RuntimeError("track_gpu.launch requires a CUDA device")
    get = rospy.get_param
    video = get("~video")
    source_rate = float(get("~rate", 30))
    if source_rate <= 0:
        raise ValueError("Playback rate must be positive")
    realtime = get("~realtime", True)
    profile_mfe = get("~profile_mfe", False)
    wall_bins = defaultdict(float) if get("~profile_wall", False) else None
    warp_backend = get("~warp_backend", "torch")
    mode = get("~pipeline_mode", "legacy")
    warmup_frames = get("~warmup_frames", 0)
    if warmup_frames < 0 or (warmup_frames and mode not in ("legacy", "parity")):
        raise ValueError("warmup_frames requires legacy or parity and a nonnegative count")
    reuse_gray = get("~reuse_gray", True)
    buf_library = get("~buf_ccl_library", "/tmp/mgmd-buf-ccl.so")
    if mode not in ("legacy", "parity"):
        raise ValueError("Expected legacy or parity")
    confirm_frames = get("~confirm_frames", 3 if mode == "parity" else 0)
    enable_lac, enable_lad = get("~enable_lac", True), get("~enable_lad", True)
    if not (enable_lac and enable_lad):
        if mode != "parity":
            raise ValueError("Independent LAC/LAD switches require parity mode")
        confirm_frames = 0
    detection_source = "lad" if enable_lad else ("lac" if enable_lac else "tf")
    compute_lanes = get("~compute_lanes", 1 if mode == "parity" else 2)
    if compute_lanes not in (1, 2) or (compute_lanes == 1 and mode != "parity"):
        raise ValueError("compute_lanes=1 requires parity mode; parity supports one or two lanes")
    if confirm_frames < 0 or (confirm_frames and (mode != "parity" or confirm_frames < 2)):
        raise ValueError("confirm_frames must be 0 (disabled) or at least 2 in parity mode")
    tracked_total = reused_total = reused_windows = 0
    playback = f"Source {source_rate:g} Hz" if realtime else "Full-frame playback"
    limit = get("~limit", 0)
    decoder_backend = get("~decoder_backend", "libav")
    if decoder_backend not in ("libav", "opencv"):
        raise ValueError("decoder_backend must be libav or opencv")
    detections = rospy.Publisher("/mav/detections", DetectionArray, queue_size=10)
    debug = (rospy.Publisher("/mav/debug_image", Image, queue_size=1)
             if get("~preview", True) else None)
    terminal_detections = get("~terminal_detections", False)
    preview_library = get("~preview_library", "")
    counts = {"read": 0, "skipped": 0}
    processed = detected = 0
    recent = deque()
    stages = []
    latencies = defaultdict(list)
    output_intervals = defaultdict(list)
    previous_detection_published = previous_preview_published = None
    raw_previews = 0
    mfe_samples = defaultdict(list)
    elapsed = 0.
    resident = None
    ransac_graph = get("~ransac_graph", False)
    gray_library = get("~gray_library", "")
    morphology_library = get("~morphology_library", "")
    warp_diff_library = get("~warp_diff_library", "")
    lad_batch, lad_graph = get("~lad_batch", False), get("~lad_graph", False)
    if (lad_batch or lad_graph) and not (get("~resident_library", "") and mode == "parity" and enable_lad):
        raise ValueError("LAD batching and graph replay require enabled GPU-resident LAD in parity mode")
    if get("~resident_library", ""):
        if mode != "parity" or decoder_backend != "opencv":
            raise ValueError("Resident experiment requires parity and OpenCV NVDEC")
        from mgmd_onnx.resident_ops import ResidentOps
        resident = ResidentOps(get("~resident_library"), get("~resident_split_head", False))
    if decoder_backend == "opencv":
        from mgmd_onnx.cuda_opencv_decoder import OpenCvCudaDecoder
        source = OpenCvCudaDecoder(video, get("~decoder_leading_frames", 0), bool(resident))
    else:
        source = CudaDecoder(get("~decoder_library"), video)
    with torch.inference_mode(), source as decoder, ExitStack() as stack:
        first = decoder.read()
        if first is None:
            raise RuntimeError("Video has no decodable frames")
        counts["read"] = 1
        height, width = first.image.shape[:2]
        worker = None
        threaded = debug is not None and os.getenv("MGMD_ASYNC_PREVIEW") == "1"
        if threaded and not preview_library:
            raise ValueError("Async preview requires the CUDA compositor")
        gpu_preview = None
        if debug is not None and preview_library:
            from mgmd_onnx.cuda_preview import CudaPreview
            stream = torch.cuda.Stream() if threaded else torch.cuda.current_stream()
            with torch.cuda.stream(stream):
                gpu_preview = CudaPreview(preview_library, first.image, resident)
            rospy.loginfo("GPU preview compositor: %dx%d with CUDA boxes and HUD", width, height)
        if enable_lad and min(height, width) < 320:
            raise ValueError("GPU LAD requires both dimensions to be at least 320")
        library = get("~tf_library")
        custom = get("~custom_cuda_library", "")
        parity = None
        pipe = None
        if custom:
            if (mode != "parity" or compute_lanes != 1 or not resident or confirm_frames != 3
                    or not enable_lac or not enable_lad or warp_backend != "opencv" or lad_graph
                    or lad_batch or get("~dispatch_idle", False)):
                raise ValueError("Custom CUDA requires single-lane resident parity, three-frame "
                                 "confirmation and no separate LAD graph/batch or idle dispatch")
            from scripts.experiments.custom_cuda.ros_lane import CustomLane
            parity = CustomLane(custom, library, width, height, resident, buf_library,
                                gray_library, morphology_library, warp_diff_library,
                                ransac_graph, reuse_gray)
            precision = "FP16/FP32" if parity.engine.precision == "fp16" else "FP32"
            rospy.loginfo("Custom CUDA %s: GPU confirmation, device LAD batches of %d",
                          precision, parity.engine.slots)
        elif mode == "parity":
            parity = ParityPipeline(library, width, height, warp_backend, reuse_gray, stack,
                                    buf_library=buf_library, confirm_frames=confirm_frames,
                                    compute_lanes=compute_lanes, enable_lac=enable_lac,
                                    enable_lad=enable_lad, resident_ops=resident,
                                    ransac_graph=ransac_graph, gray_library=gray_library,
                                    morphology_library=morphology_library, warp_diff_library=warp_diff_library,
                                    lad_batch=lad_batch, lad_graph=lad_graph)
            rospy.loginfo("GPU compute topology: %d detection lane(s), TF %s",
                          compute_lanes, "on the lane stream" if compute_lanes == 1 else "on a shared stream")
        else:
            pipe = CudaPipeline(library, width, height, warp_backend=warp_backend,
                                ransac_graph=ransac_graph, gray_library=gray_library,
                                morphology_library=morphology_library, warp_diff_library=warp_diff_library)
        torch.cuda.synchronize()
        rospy.loginfo("GPU MFE optimizations: ransac_graph=%s fused_gray=%s", ransac_graph, bool(gray_library))
        rospy.loginfo("GPU MFE motion optimizations: morphology=%s warp_diff=%s",
                      bool(morphology_library), bool(warp_diff_library))
        rospy.loginfo("GPU LAD optimizations: batch=%s graph=%s", lad_batch, lad_graph)
        rospy.loginfo("GPU path initialized: NVDEC, MFE, TF (%dx%d), LAC=%s LAD=%s confirm_frames=%d",
                      width, height, enable_lac, enable_lad, confirm_frames)
        rospy.loginfo("MFE warp backend: %s; pipeline mode: %s", warp_backend, mode)
        rospy.loginfo("GPU decoder backend: %s", decoder_backend)
        prefetched = deque()
        if warmup_frames:
            warm_started = time.perf_counter()
            frames = [first]
            target = warmup_frames + 2
            for _ in range(1, min(target, limit) if limit else target):
                frame = decoder.read()
                if frame is None:
                    break
                frames.append(frame)
            prefetched.extend(frames[1:])
            samples = ((tuple(frames[i:i + 3]), None, None)
                       for i in range(len(frames) - 2))
            warmed = 0
            if parity:
                for _, job, _ in parity.windows(samples):
                    _, status, _, _, _ = job.result()
                    if status.item():
                        raise RuntimeError("CUDA TF failed during warmup")
                    warmed += 1
                parity.reset_after_warmup()
            else:
                for (a, b, c), _, _ in samples:
                    _, status, _, _ = pipe.step(a.image, b.image, c.image, b.seq)
                    if status.item():
                        raise RuntimeError("CUDA TF failed during warmup")
                    warmed += 1
                pipe.tf.reset()
            torch.cuda.synchronize()
            rospy.loginfo("GPU warmup: %d windows in %.3fs", warmed,
                          time.perf_counter() - warm_started)
        shared = None
        if fifo := os.getenv("MGMD_NVENC_PREVIEW_FIFO"):
            from shared_preview import Producer

            if (width, height) not in ((1920, 1080), (3840, 2160)) or not realtime or debug is not None:
                raise ValueError("Shared NVENC preview requires real-time 1080p or 4K input with ROS image preview disabled")
            shared = Producer(width, height, fifo, preview_library, source_rate)
            stack.callback(shared.close)

        pts_file = os.getenv("MGMD_PREVIEW_PTS")
        source_times = json.loads(Path(pts_file).read_text()) if shared and pts_file else None
        started = time.perf_counter()
        if threaded:
            from mgmd_onnx.async_preview import AsyncPreview
            worker = AsyncPreview(gpu_preview, debug, started, source_rate if realtime else None)
            stack.callback(worker.close)
        startup_processed = 0
        first_publish_ms = None
        dispatch_idle = parity is not None and get("~dispatch_idle", compute_lanes == 2)
        dispatch_stats = defaultdict(float)
        source_bins = (defaultdict(float) if wall_bins is not None else None) if dispatch_idle else wall_bins
        windows = ready_windows(decoder, first, limit, started, source_rate, realtime,
                                profile_mfe, counts, source_bins, prefetched,
                                preview_skipped=debug is not None or shared is not None,
                                source_times=source_times)
        if dispatch_idle:
            windows = parity.available_windows(windows, dispatch_stats)
            stack.callback(windows.close)
        elif parity:
            windows = parity.windows(windows)
        for (previous, center, following), job, mfe_timing in windows:
            begin = time.perf_counter()
            offset = source_times[center.seq] if source_times is not None else center.seq / source_rate
            source_due = started + offset
            if job is SKIPPED_WINDOW:
                if shared:
                    fps_text = detection_hud(recent, started, begin)
                    shared.submit(center, [], [f"{fps_text}   {playback} Frame {center.seq + 1} No detection"],
                                  source_due)
                    continue
                if worker:
                    worker.submit(center, Header(seq=center.seq, stamp=rospy.Time.now(), frame_id="camera"))
                    continue
                # NVDEC may still be writing the frame on its own stream.
                if center.ready is not None:
                    torch.cuda.current_stream().wait_event(center.ready)
                payload = center.image.cpu().numpy().tobytes()
                header = Header(seq=center.seq, stamp=rospy.Time.now(), frame_id="camera")
                debug.publish(Image(header=header, height=height, width=width, encoding="bgr8",
                                    step=width * 3, data=payload))
                published = time.perf_counter()
                if previous_preview_published is not None:
                    output_intervals["preview"].append(1000 * (published - previous_preview_published))
                previous_preview_published = published
                if wall_bins is not None:
                    wall_bins["raw_preview"] += published - begin
                raw_previews += 1
                continue
            reuse_count = 0
            if parity:
                boxes, status, candidates, stage_ms, (tracked, reuse_count) = job.result()
                tracked_total += tracked
            else:
                frame_ids = (previous.seq, center.seq, following.seq) if reuse_gray else None
                boxes, status, candidates, timing = pipe.step(
                    previous.image, center.image, following.image, center.seq, mfe_timing,
                    frame_ids=frame_ids)
            compute_done = time.perf_counter()
            if wall_bins is not None:
                wall_bins["wait_parity" if parity else "legacy_compute"] += compute_done - begin
            # Detection metadata and the optional display image cross the ROS boundary here.
            if custom:
                error, data = int(status), parity.data
                reused_total += reuse_count
                reused_windows += bool(reuse_count)
            elif resident:
                header_row = boxes.new_zeros((1, 6))
                header_row[0, :2] = torch.cat((status, candidates))
                header_data, *data = torch.cat((header_row, boxes)).tolist()
                error, candidates = map(int, header_data[:2])
            else:
                error, data = status.item(), boxes.tolist()
            if error:
                raise RuntimeError("CUDA TF failed with status {}".format(error))
            verified_count = len(data) - reuse_count
            if parity and parity.confirmed is not None:
                if resident:
                    parity.confirmed.observe(center.seq, boxes, reuse_count)
                else:
                    parity.confirmed.observe(center.seq, data[:verified_count], data[verified_count:])
                reused_total += reuse_count
                reused_windows += bool(reuse_count)
            if wall_bins is not None:
                wall_bins["detection_readback"] += time.perf_counter() - compute_done
            if not parity:
                timing[-1].synchronize()
                stage_ms = [a.elapsed_time(b) for a, b in zip(timing, timing[1:])]
            subtotals = defaultdict(float)
            if mfe_timing:
                for (_, start), (name, end) in zip(mfe_timing, mfe_timing[1:]):
                    if name != "start":
                        subtotals[name] += start.elapsed_time(end)
                for name, total in subtotals.items():
                    mfe_samples[name].append(total)
            now = time.perf_counter()
            elapsed += now - begin
            stages.append(stage_ms)
            recent.append((now, stage_ms, subtotals))
            while len(recent) > 1 and recent[1][0] < now - 2:
                recent.popleft()
            header = Header(seq=center.seq, stamp=rospy.Time.now(), frame_id="camera")
            publish_started = time.perf_counter() if wall_bins is not None else None
            sources = [detection_source] * verified_count + ["tf"] * reuse_count
            track_ids = [int(row[5]) for row in data]
            detections.publish(build_detection_array(
                header, width, height, [row[:4] for row in data], [row[4] for row in data],
                sources, candidates, *stage_ms, track_ids=track_ids))
            detection_published = time.perf_counter()
            if shared:
                fps_text = detection_hud(recent, started, detection_published)
                shared.submit(center, data, [f"{fps_text}   {playback} Frame {center.seq + 1} Targets {len(data)}"],
                              source_due)
            if terminal_detections and data:
                rows = [
                    {"id": track_id, "bbox_xyxy": [round(value, 2) for value in row[:4]],
                     "score": round(row[4], 4), "source": source}
                    for row, track_id, source in zip(data, track_ids, sources)
                ]
                print("DETECTIONS " + json.dumps({"frame": center.seq, "detections": rows},
                                                  separators=(",", ":")), flush=True)
            if previous_detection_published is not None:
                output_intervals["detection"].append(1000 * (detection_published - previous_detection_published))
            previous_detection_published = detection_published
            if wall_bins is not None:
                preview_started = detection_published
                wall_bins["detection_publish"] += preview_started - publish_started
            if worker:
                lines = hud_lines(playback, processed + 1, counts["skipped"], recent, now)
                worker.submit(center, header, boxes, lines, detection_published)
                preview_published = detection_published  # startup uses detection time in async mode
            elif debug is not None:
                text = hud_lines(playback, processed + 1, counts["skipped"], recent, now)
                if gpu_preview is None:
                    preview = preview_image(center.image, boxes)
                else:
                    gpu_preview.draw(center.image, boxes, text)
                if wall_bins is not None:
                    download_started = time.perf_counter()
                    wall_bins["preview_overlay_enqueue"] += download_started - preview_started
                image = preview.cpu().numpy() if gpu_preview is None else gpu_preview.download()
                if wall_bins is not None:
                    hud_started = time.perf_counter()
                    wall_bins["preview_download_and_gpu_wait"] += hud_started - download_started
                if gpu_preview is None:
                    add_hud(image, text)
                payload = image.tobytes()
                if wall_bins is not None:
                    image_publish_started = time.perf_counter()
                    wall_bins["preview_hud_and_pack"] += image_publish_started - hud_started
                debug.publish(Image(header=header, height=height, width=width, encoding="bgr8",
                                    step=width * 3, data=payload))
                preview_published = time.perf_counter()
                if previous_preview_published is not None:
                    output_intervals["preview"].append(1000 * (preview_published - previous_preview_published))
                previous_preview_published = preview_published
                if wall_bins is not None:
                    wall_bins["preview_publish"] += preview_published - image_publish_started
            else:
                preview_published = detection_published
            processed += 1
            since_start = preview_published - started
            if first_publish_ms is None:
                first_publish_ms = 1000 * since_start
            startup_processed += since_start <= 3
            detected += bool(data)
            latencies["input_to_detection"].append(1000 * (detection_published - center.input_started))
            if parity:
                timeline = (center.input_started, center.input_read, following.input_started,
                            following.input_read, following.window_admitted, center.compute_finished,
                            compute_done, detection_published)
                parts = ("center_read", "wait_for_next_read", "next_read", "playback_pacing",
                         "admitted_to_compute_finished", "compute_finished_to_main", "prepare_and_publish_detection")
                for name, before, after in zip(parts, timeline, timeline[1:]):
                    latencies[name].append(1000 * (after - before))
            if realtime:
                latencies["source_to_detection"].append(1000 * (detection_published - source_due))
            if debug is not None and not worker:
                latencies["input_to_preview"].append(1000 * (preview_published - center.input_started))
                latencies["publish_detection_to_preview"].append(1000 * (preview_published - detection_published))
                if realtime:
                    latencies["source_to_preview"].append(1000 * (preview_published - source_due))
            if processed % 50 == 0:
                rospy.loginfo("GPU progress: %d frames, %.2f fps", processed,
                              processed / (time.perf_counter() - started))
        if worker:
            worker.close()
            raw_previews = worker.raw
            output_intervals["preview"] = worker.intervals
            latencies.update(worker.times)
        detector_end = time.perf_counter()
        wall = detector_end - started
        if shared:
            shared.close()
            Path(os.environ["MGMD_NVENC_PREVIEW_TIMINGS"]).write_text(json.dumps(
                dict(start=started, detector_end=detector_end, encoded_size=[width, height],
                     dropped=shared.dropped, frames=shared.rows)))
        if parity:
            rospy.loginfo("GPU track confirmation: frames=%d tf_track_rows=%d reused_rows=%d windows_with_reuse=%d",
                          confirm_frames, tracked_total, reused_total, reused_windows)
        if first_publish_ms is not None:
            rospy.loginfo("GPU playback startup: first_publish=%.2fms windows_first_3s=%d",
                          first_publish_ms, startup_processed)
        if dispatch_idle and processed:
            rospy.loginfo("GPU idle dispatch: queued_peak=%d wait_for_lane_ms_per_window=%.3f "
                          "source_ms_per_window=%s", dispatch_stats["queued_peak"],
                          1000 * dispatch_stats["wait_for_lane"] / processed,
                          json.dumps({name: round(1000 * value / processed, 3)
                                      for name, value in (source_bins or {}).items()}))
        if wall_bins is not None and processed:
            wall_bins["other"] = wall - sum(wall_bins.values())
            rospy.loginfo("GPU wall ledger: %s", json.dumps({
                "mode": mode, "read": counts["read"], "processed": processed,
                "skipped": counts["skipped"], "wall_s": wall,
                "ms_per_window": {key: round(seconds * 1000 / processed, 3)
                                  for key, seconds in wall_bins.items()},
            }, sort_keys=True))
        rospy.loginfo("GPU summary: read=%d processed=%d skipped=%d detection_frames=%d wall=%.3fs "
                      "fps=%.2f compute_mean=%.2fms",
                      counts["read"], processed, counts["skipped"], detected, wall,
                      processed / max(wall, 1e-6),
                      1000 * elapsed / max(processed, 1))
        if debug is not None:
            rospy.loginfo("GPU preview summary: published=%d raw_skipped=%d",
                          worker.published if worker else processed + raw_previews, raw_previews)
            if worker:
                rospy.loginfo("GPU async preview: dropped=%d dropped_raw=%d",
                              worker.dropped, worker.dropped_raw)
        if realtime and processed:
            playback_latency = latencies["source_to_preview" if latencies.get("source_to_preview") else "source_to_detection"]
            rospy.loginfo("GPU source-to-publish latency (ms p50/p95): %.2f/%.2f",
                          *np.percentile(playback_latency, (50, 95)))
        for label, groups in (("frame latency", latencies), ("output interval", output_intervals)):
            if not groups:
                continue
            summary = {}
            for name, samples in groups.items():
                if not samples:
                    continue
                p50, p90, p95 = np.percentile(samples, (50, 90, 95))
                summary[name] = {"n": len(samples), "mean": round(mean(samples), 3),
                                 "p50": round(float(p50), 3), "p90": round(float(p90), 3),
                                 "p95": round(float(p95), 3)}
            rospy.loginfo("GPU %s (ms): %s", label, json.dumps(summary, sort_keys=True))
        if stages:
            average = np.mean(stages, axis=0)
            p95 = np.percentile(stages, 95, axis=0)
            rospy.loginfo("GPU stages (ms mean/p95): %s; slowest=%s",
                          ", ".join(f"{name}={avg:.2f}/{tail:.2f}"
                                    for name, avg, tail in zip(STAGES, average, p95)),
                          STAGES[int(np.argmax(average))])
        for name, samples in sorted(mfe_samples.items(), key=lambda row: mean(row[1]), reverse=True):
            rospy.loginfo("MFE profile: %s n=%d mean=%.3f p50=%.3f p95=%.3f ms",
                          name, len(samples), mean(samples),
                          np.percentile(samples, 50), np.percentile(samples, 95))


if __name__ == "__main__":
    main()
