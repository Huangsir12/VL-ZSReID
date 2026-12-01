from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vlzsreid.core.config import CropConfig
from vlzsreid.core.types import Frame


@dataclass
class CropCandidate:
    crop: np.ndarray
    quality: float
    frame_ts: float
    bbox: tuple[float, float, float, float]


class CropSelector:
    """Buffer track crops and emit one high-quality crop per local track.

    The emitted crop is what the fast path embeds and GIM associates once;
    TID then prevents repeated work for the same local track.
    """

    def __init__(self, config: CropConfig):
        self.config = config
        self._buffers: dict[tuple[str, int], list[CropCandidate]] = {}
        self._emitted: set[tuple[str, int]] = set()

    def add(
        self,
        camera_id: str,
        track_id: int,
        frame: Frame,
        bbox: tuple[float, float, float, float],
        score: float,
    ) -> CropCandidate | None:
        key = (camera_id, int(track_id))
        if key in self._emitted:
            return None

        candidate = self._make_candidate(frame, bbox, score)
        if candidate is None:
            return None

        if self.config.policy == "first":
            self._emitted.add(key)
            return candidate

        buffer = self._buffers.setdefault(key, [])
        buffer.append(candidate)
        if len(buffer) < max(1, int(self.config.k)):
            return None

        best = max(buffer, key=lambda c: c.quality)
        self._emitted.add(key)
        self._buffers.pop(key, None)
        return best

    def remove(self, camera_id: str, track_id: int) -> None:
        key = (camera_id, int(track_id))
        self._buffers.pop(key, None)
        self._emitted.discard(key)

    def _make_candidate(self, frame: Frame, bbox, score: float) -> CropCandidate | None:
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        if w <= 1 or h <= 1:
            return None
        margin_x = w * float(self.config.margin)
        margin_y = h * float(self.config.margin)
        cx1 = int(max(0, x1 - margin_x))
        cy1 = int(max(0, y1 - margin_y))
        cx2 = int(min(frame.width, x2 + margin_x))
        cy2 = int(min(frame.height, y2 + margin_y))
        if cx2 - cx1 < self.config.min_size or cy2 - cy1 < self.config.min_size:
            return None
        crop = frame.image[cy1:cy2, cx1:cx2].copy()
        if crop.size == 0:
            return None

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        area_ratio = (w * h) / max(1.0, float(frame.width * frame.height))
        truncation = 0.0
        if x1 <= 2 or y1 <= 2 or x2 >= frame.width - 2 or y2 >= frame.height - 2:
            truncation = 1.0
        quality = (
            0.45 * float(score)
            + 0.35 * min(1.0, area_ratio / 0.05)
            + 0.20 * min(1.0, sharpness / 500.0)
            - 0.15 * truncation
        )
        return CropCandidate(
            crop=crop,
            quality=float(quality),
            frame_ts=float(frame.timestamp),
            bbox=(float(x1), float(y1), float(x2), float(y2)),
        )
