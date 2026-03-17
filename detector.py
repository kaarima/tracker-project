from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

from utils import BBox, clamp_bbox, nms_boxes


@dataclass
class HOGPersonDetector:
    """
    Lightweight CPU detector using OpenCV's HOG + default SVM for pedestrians.
    """

    win_stride: Tuple[int, int] = (8, 8)
    padding: Tuple[int, int] = (8, 8)
    scale: float = 1.05
    hit_threshold: float = 0.0
    nms_iou_thresh: float = 0.4

    def __post_init__(self) -> None:
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame_bgr: np.ndarray) -> List[BBox]:
        """
        Returns a list of bounding boxes in (x, y, w, h).
        """
        h, w = frame_bgr.shape[:2]

        # HOG works on grayscale too, but BGR is fine; OpenCV will handle it.
        rects, weights = self._hog.detectMultiScale(
            frame_bgr,
            winStride=self.win_stride,
            padding=self.padding,
            scale=self.scale,
            hitThreshold=self.hit_threshold,
        )

        boxes: List[BBox] = []
        scores: List[float] = []
        for (x, y, bw, bh), wt in zip(rects, weights):
            # Slightly tighten the boxes (common heuristic for HOG people detector).
            x = int(x + 0.05 * bw)
            y = int(y + 0.08 * bh)
            bw = int(bw * 0.90)
            bh = int(bh * 0.90)
            bbox = clamp_bbox((x, y, bw, bh), w, h)
            boxes.append(bbox)
            scores.append(float(wt))

        boxes = nms_boxes(boxes, scores=scores, iou_thresh=self.nms_iou_thresh)
        return boxes

