from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

from vlzsreid.core.types import Detection, Frame
from vlzsreid.io.synthetic import SyntheticScene


class Detector(Protocol):
    def detect(self, frame: Frame) -> list[Detection]: ...


class SyntheticDetector:
    """Ground-truth boxes from the synthetic scene (demo/testing only)."""

    def __init__(self, scene: SyntheticScene):
        self.scene = scene

    def detect(self, frame: Frame) -> list[Detection]:
        return [
            Detection(bbox=bbox, score=score, class_id=0)
            for bbox, _person_id, score in self.scene.boxes_at(frame.timestamp)
        ]


class MotionDetector:
    """CPU fallback: frame differencing + contour boxes.

    Intentionally simple. It keeps the M0 pipeline runnable without YOLO
    weights or a GPU, and assumes a mostly static camera. Production/accuracy
    runs should use ``UltralyticsBackend`` (YOLO11n + ByteTrack).
    """

    def __init__(
        self,
        diff_threshold: int = 22,
        min_area: float = 450.0,
        max_area_ratio: float = 0.30,
        warmup_frames: int = 2,
        max_detections: int = 12,
    ):
        self.diff_threshold = int(diff_threshold)
        self.min_area = float(min_area)
        self.max_area_ratio = float(max_area_ratio)
        self.warmup_frames = int(warmup_frames)
        self.max_detections = int(max_detections)
        self._prev_gray: np.ndarray | None = None
        self._seen = 0
        self._kernel_open = np.ones((3, 3), np.uint8)
        self._kernel_dilate = np.ones((7, 7), np.uint8)

    def detect(self, frame: Frame) -> list[Detection]:
        gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        self._seen += 1
        if self._prev_gray is None:
            self._prev_gray = gray
            return []
        diff = cv2.absdiff(gray, self._prev_gray)
        self._prev_gray = gray
        if self._seen <= self.warmup_frames:
            return []

        fg = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)[1]
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self._kernel_open)
        fg = cv2.dilate(fg, self._kernel_dilate, iterations=2)
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        frame_area = float(frame.width * frame.height)
        detections: list[Detection] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < self.min_area or area > frame_area * self.max_area_ratio:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if h < 28 or w < 10 or h < 0.9 * w:
                continue
            score = float(np.clip(0.35 + 4.0 * area / frame_area, 0.35, 0.95))
            detections.append(Detection(bbox=(x, y, x + w, y + h), score=score, class_id=0))

        detections.sort(
            key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]),
            reverse=True,
        )
        return detections[: self.max_detections]
