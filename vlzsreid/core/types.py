from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

CameraSource = str


@dataclass
class CameraConfig:
    camera_id: str
    source: str
    location: tuple[float, float] | None = None
    fps: float | None = None
    resolution: tuple[int, int] | None = None
    neighbors: list[str] = field(default_factory=list)
    time_offset: float = 0.0

    @property
    def is_synthetic(self) -> bool:
        return self.source.startswith("synthetic:")


@dataclass
class Frame:
    camera_id: str
    frame_id: int
    timestamp: float
    image: np.ndarray

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    score: float = 1.0
    class_id: int = 0


@dataclass
class TrackObservation:
    track_id: int
    bbox: tuple[float, float, float, float]
    score: float = 1.0


@dataclass
class Track:
    camera_id: str
    track_id: int
    bbox: tuple[float, float, float, float]
    score: float
    first_ts: float
    last_ts: float
    hits: int = 1
    age: int = 1
    missed: int = 0
    state: Literal["active", "lost", "ended"] = "active"
    global_id: str | None = None
    identity_state: Literal["new", "confirming", "confirmed"] = "new"

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "track_id": int(self.track_id),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "score": round(float(self.score), 4),
            "first_ts": round(float(self.first_ts), 3),
            "last_ts": round(float(self.last_ts), 3),
            "hits": int(self.hits),
            "age": int(self.age),
            "missed": int(self.missed),
            "state": self.state,
            "global_id": self.global_id,
            "identity_state": self.identity_state,
        }


def bbox_area(bbox: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = bbox_area(a) + bbox_area(b) - inter
    return inter / union if union > 0 else 0.0
