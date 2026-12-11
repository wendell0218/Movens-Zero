from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

from movens_zero.media import decode_video_segment, probe_video

SMALL_PIXELS = 90.0
TARGET_PIXELS = 120.0
DETECTION_FPS = 5.0
DETECTION_HEIGHT = 720
SCORE_THRESHOLD = 0.5
WINDOW_SECONDS = 0.6
WINDOW_STEP_SECONDS = 0.4
FIT_MARGIN = 1.1
MAX_MISSES = 5


def _decode_for_detection(path: Path, width: int, height: int, seconds: float | None = None) -> tuple[np.ndarray, float]:
    scale = min(1.0, DETECTION_HEIGHT / float(height))
    target_width = max(2, int(round(width * scale / 2.0)) * 2)
    target_height = max(2, int(round(height * scale / 2.0)) * 2)
    limit = [] if seconds is None else ["-t", f"{seconds:.6f}"]
    command = ["ffmpeg", "-v", "error", "-i", str(path), *limit, "-vf",
               f"fps={DETECTION_FPS},scale={target_width}:{target_height}",
               "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed to decode {path}: {result.stderr.decode('utf-8', errors='ignore')}")
    frame_size = target_width * target_height * 3
    count = len(result.stdout) // frame_size
    frames = np.frombuffer(result.stdout[: count * frame_size], dtype=np.uint8)
    return frames.reshape(count, target_height, target_width, 3), width / float(target_width)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / max(union, 1e-9)


def load_detector(device: str = "cuda:0"):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2

    return fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1,
                                      box_score_thresh=SCORE_THRESHOLD).to(device).eval()


def _track(previous: np.ndarray | None, found: np.ndarray, misses: int) -> tuple[np.ndarray | None, int]:
    if not len(found):
        return None, misses + 1
    if previous is None or misses >= MAX_MISSES:
        return found[int(np.argmax((found[:, 2] - found[:, 0]) * (found[:, 3] - found[:, 1])))], 0
    overlaps = np.array([_iou(previous, box) for box in found])
    if overlaps.max() > 0.1:
        return found[int(np.argmax(overlaps))], 0
    size = max(previous[2] - previous[0], previous[3] - previous[1])
    sizes = np.maximum(found[:, 2] - found[:, 0], found[:, 3] - found[:, 1])
    distance = np.hypot(found[:, 0] + found[:, 2] - previous[0] - previous[2],
                        found[:, 1] + found[:, 3] - previous[1] - previous[3]) / 2
    near = (distance < size) & (sizes > size / 2) & (sizes < size * 2)
    if near.any():
        return found[int(np.argmin(np.where(near, distance, np.inf)))], 0
    return None, misses + 1


def detect_main_person(path: Path, device: str = "cuda:0", seconds: float | None = None,
                       detector=None) -> tuple[np.ndarray, np.ndarray, int, int]:
    width, height, _, _ = probe_video(path)
    frames, scale = _decode_for_detection(path, width, height, seconds)
    model = load_detector(device) if detector is None else detector
    times, boxes, previous, misses = [], [], None, 0
    with torch.inference_mode():
        for start in range(0, len(frames), 8):
            batch = torch.from_numpy(frames[start:start + 8].copy()).to(device).permute(0, 3, 1, 2).float() / 255.0
            for offset, output in enumerate(model(list(batch))):
                found = output["boxes"][output["labels"] == 1].float().cpu().numpy() * scale
                box, misses = _track(previous, found, misses)
                if box is None:
                    continue
                previous = box
                times.append((start + offset) / DETECTION_FPS)
                boxes.append(previous)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.asarray(times, dtype=np.float64), np.asarray(boxes, dtype=np.float64).reshape(-1, 4), width, height


class PersonZoom:

    def __init__(self, times: np.ndarray, boxes: np.ndarray, width: int, height: int, size_pixels: int):
        self.times, self.boxes, self.width, self.height = times, boxes, width, height
        sizes = np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
        person = float(np.median(sizes)) if len(boxes) else 0.0
        self.person_pixels = person * float(np.sqrt(size_pixels / float(width * height)))
        ratio = self.person_pixels / TARGET_PIXELS
        for start in np.arange(0.0, float(times.max()) + 1e-6 if len(times) else 0.0, WINDOW_STEP_SECONDS):
            x0, y0, x1, y1 = self._union(start, WINDOW_SECONDS)
            ratio = max(ratio, FIT_MARGIN * (x1 - x0) / width, FIT_MARGIN * (y1 - y0) / height)
        self.ratio = float(min(1.0, ratio))
        self.enabled = bool(len(boxes) and self.person_pixels < SMALL_PIXELS and self.ratio < 1.0)

    @classmethod
    def from_video(cls, path: Path, size_pixels: int, device: str = "cuda:0", seconds: float | None = None,
                   detector=None) -> "PersonZoom":
        return cls(*detect_main_person(Path(path), device, seconds, detector), size_pixels=size_pixels)

    def _union(self, start_seconds: float, duration_seconds: float) -> tuple[float, float, float, float]:
        inside = (self.times >= start_seconds - 1e-6) & (self.times <= start_seconds + duration_seconds + 1e-6)
        boxes = self.boxes[inside] if inside.any() else self.boxes[[int(np.argmin(np.abs(self.times - start_seconds)))]]
        return boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()

    def view(self, start_seconds: float, duration_seconds: float) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = self._union(start_seconds, duration_seconds)
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = self.width * self.ratio, self.height * self.ratio
        return float(np.clip(center_x - w / 2, 0, self.width - w)), float(np.clip(center_y - h / 2, 0, self.height - h)), w, h

    def decode(self, path, start_seconds, duration_seconds, sample_fps, size_pixels):
        crop = self.view(float(start_seconds), float(duration_seconds)) if self.enabled else None
        return decode_video_segment(path, start_seconds, duration_seconds, sample_fps, size_pixels, crop)
