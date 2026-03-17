from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import time

import cv2
import numpy as np


BBox = Tuple[int, int, int, int]  # (x, y, w, h)


def clamp_bbox(bbox: BBox, frame_w: int, frame_h: int) -> BBox:
    x, y, w, h = bbox
    x = max(0, min(int(x), frame_w - 1))
    y = max(0, min(int(y), frame_h - 1))
    w = max(1, min(int(w), frame_w - x))
    h = max(1, min(int(h), frame_h - y))
    return x, y, w, h


def bbox_center(bbox: BBox) -> Tuple[float, float]:
    x, y, w, h = bbox
    return (x + w / 2.0, y + h / 2.0)


def euclidean(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return float((dx * dx + dy * dy) ** 0.5)


def nms_boxes(boxes: List[BBox], scores: Optional[List[float]] = None, iou_thresh: float = 0.4) -> List[BBox]:
    """
    Classic NMS for (x, y, w, h) boxes. HOG is noisy; NMS reduces duplicates.
    """
    if not boxes:
        return []

    rects = np.array(boxes, dtype=np.float32)  # [N, 4] in xywh
    x1 = rects[:, 0]
    y1 = rects[:, 1]
    x2 = rects[:, 0] + rects[:, 2]
    y2 = rects[:, 1] + rects[:, 3]

    if scores is None:
        order = np.argsort((x2 - x1) * (y2 - y1))  # area-based heuristic
    else:
        order = np.argsort(np.array(scores, dtype=np.float32))

    keep: List[int] = []
    while order.size > 0:
        i = int(order[-1])
        keep.append(i)
        order = order[:-1]
        if order.size == 0:
            break

        xx1 = np.maximum(x1[i], x1[order])
        yy1 = np.maximum(y1[i], y1[order])
        xx2 = np.minimum(x2[i], x2[order])
        yy2 = np.minimum(y2[i], y2[order])

        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h

        area_i = (x2[i] - x1[i]) * (y2[i] - y1[i])
        area_o = (x2[order] - x1[order]) * (y2[order] - y1[order])
        union = area_i + area_o - inter + 1e-9
        iou = inter / union

        order = order[iou < float(iou_thresh)]

    return [boxes[i] for i in keep]


def draw_bbox(frame: np.ndarray, bbox: BBox, color: Tuple[int, int, int], thickness: int = 2) -> None:
    x, y, w, h = bbox
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)


def draw_label(
    frame: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    color: Tuple[int, int, int],
    scale: float = 0.6,
    thickness: int = 2,
) -> None:
    # Draw a readable label with a dark background.
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = origin
    y = max(th + 2, y)
    cv2.rectangle(frame, (x, y - th - baseline - 4), (x + tw + 6, y + 2), (0, 0, 0), -1)
    cv2.putText(frame, text, (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def color_for_id(track_id: int) -> Tuple[int, int, int]:
    # Deterministic vivid-ish colors per ID.
    rng = np.random.default_rng(track_id * 9973)
    c = rng.integers(low=60, high=255, size=3, dtype=np.int32)
    return int(c[0]), int(c[1]), int(c[2])


def draw_trajectory(frame: np.ndarray, points: Iterable[Tuple[int, int]], color: Tuple[int, int, int]) -> None:
    pts = list(points)
    if len(pts) < 2:
        return
    for p1, p2 in zip(pts[:-1], pts[1:]):
        cv2.line(frame, p1, p2, color, 2, cv2.LINE_AA)


@dataclass
class FPSTimer:
    ema_alpha: float = 0.12  # lower = smoother
    _last_t: float = 0.0
    _fps_ema: float = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        if self._last_t == 0.0:
            self._last_t = now
            self._fps_ema = 0.0
            return 0.0
        dt = max(1e-9, now - self._last_t)
        fps = 1.0 / dt
        self._last_t = now
        if self._fps_ema == 0.0:
            self._fps_ema = fps
        else:
            self._fps_ema = (1.0 - self.ema_alpha) * self._fps_ema + self.ema_alpha * fps
        return float(self._fps_ema)

