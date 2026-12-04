from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

from vlzsreid.core.config import AppConfig, TrackingConfig
from vlzsreid.core.types import (
    CameraConfig,
    Detection,
    Frame,
    TrackObservation,
    bbox_area,
    bbox_iou,
)
from vlzsreid.io.synthetic import SyntheticScene
from vlzsreid.io.video_source import FrameSource, SyntheticSource
from vlzsreid.tracking.detector import MotionDetector, SyntheticDetector

logger = logging.getLogger(__name__)


class TrackingBackend(Protocol):
    name: str

    def process(self, frame: Frame) -> list[TrackObservation]: ...
    def reset(self) -> None: ...


@dataclass
class _TrackState:
    track_id: int
    bbox: tuple[float, float, float, float]
    score: float
    last_ts: float
    missed: int = 0


class IoUTracker:
    """Small IoU tracker used by the synthetic/mock backends.

    ByteTrack is used in the YOLO backend; this tracker exists so M0 can run
    on a CPU-only machine without ultralytics/torch.
    """

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30):
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self._tracks: dict[int, _TrackState] = {}
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, detections: list[Detection], timestamp: float) -> list[TrackObservation]:
        # Larger detections first makes greedy matching more stable.
        detections = sorted(detections, key=lambda d: bbox_area(d.bbox), reverse=True)
        current_ids: set[int] = set()

        if not self._tracks:
            for det in detections:
                current_ids.add(self._create(det, timestamp))
            return self._observations(current_ids)

        track_ids = list(self._tracks.keys())
        pairs: list[tuple[float, int, int]] = []
        for ti, track_id in enumerate(track_ids):
            for di, det in enumerate(detections):
                pairs.append((bbox_iou(self._tracks[track_id].bbox, det.bbox), ti, di))
        pairs.sort(key=lambda x: x[0], reverse=True)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for iou, ti, di in pairs:
            if iou < self.iou_threshold:
                break
            if ti in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(ti)
            matched_dets.add(di)
            track_id = track_ids[ti]
            state = self._tracks[track_id]
            det = detections[di]
            state.bbox = det.bbox
            state.score = det.score
            state.last_ts = timestamp
            state.missed = 0
            current_ids.add(track_id)

        for di, det in enumerate(detections):
            if di not in matched_dets:
                current_ids.add(self._create(det, timestamp))

        stale: list[int] = []
        for track_id, state in self._tracks.items():
            if track_id not in current_ids:
                state.missed += 1
                if state.missed > self.max_age:
                    stale.append(track_id)
        for track_id in stale:
            del self._tracks[track_id]

        return self._observations(current_ids)

    def _create(self, det: Detection, timestamp: float) -> int:
        track_id = self._next_id
        self._next_id += 1
        self._tracks[track_id] = _TrackState(
            track_id=track_id,
            bbox=det.bbox,
            score=det.score,
            last_ts=timestamp,
        )
        return track_id

    def _observations(self, ids: set[int]) -> list[TrackObservation]:
        return [
            TrackObservation(track_id=tid, bbox=self._tracks[tid].bbox, score=self._tracks[tid].score)
            for tid in ids
            if tid in self._tracks
        ]


class SyntheticBackend:
    name = "synthetic_iou"

    def __init__(self, scene: SyntheticScene, iou_threshold: float = 0.3, max_age: int = 30):
        self._detector = SyntheticDetector(scene)
        self._tracker = IoUTracker(iou_threshold=iou_threshold, max_age=max_age)

    def process(self, frame: Frame) -> list[TrackObservation]:
        return self._tracker.update(self._detector.detect(frame), frame.timestamp)

    def reset(self) -> None:
        self._tracker.reset()


class MockBackend:
    name = "motion_iou"

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 30):
        self._detector = MotionDetector()
        self._tracker = IoUTracker(iou_threshold=iou_threshold, max_age=max_age)

    def process(self, frame: Frame) -> list[TrackObservation]:
        return self._tracker.update(self._detector.detect(frame), frame.timestamp)

    def reset(self) -> None:
        self._tracker.reset()


class UltralyticsBackend:
    name = "yolo11_bytetrack"

    def __init__(self, tracking: TrackingConfig, device: str = "auto"):
        from ultralytics import YOLO  # lazy import: optional dependency

        self._tracking = tracking
        if device == "auto":
            import torch

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._device = str(device)
        self._model = YOLO(tracking.detector)
        if self._device != "cpu":
            self._model.to(self._device)
        logger.info(
            "ultralytics loaded model=%s device=%s",
            tracking.detector,
            self._device,
        )

    def process(self, frame: Frame) -> list[TrackObservation]:
        kwargs = {
            "source": frame.image,
            "persist": True,
            "tracker": self._tracking.tracker,
            "conf": self._tracking.conf,
            "iou": self._tracking.iou,
            "classes": list(self._tracking.classes),
            "imgsz": int(self._tracking.imgsz),
            "verbose": False,
        }
        if self._device:
            kwargs["device"] = self._device
        results = self._model.track(**kwargs)
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or boxes.id is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        ids = boxes.id.detach().cpu().numpy().astype(int)
        return [
            TrackObservation(
                track_id=int(track_id),
                bbox=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                score=float(conf),
            )
            for b, conf, track_id in zip(xyxy, confs, ids)
        ]

    def reset(self) -> None:
        # Ultralytics keeps tracker state on the predictor. Dropping it is a
        # best-effort reset across ultralytics versions.
        self._model.predictor = None


def build_backend(
    source: FrameSource,
    camera: CameraConfig,
    config: AppConfig,
) -> TrackingBackend:
    mode = config.tracking.backend
    max_age = config.tracking.max_age

    if isinstance(source, SyntheticSource) or mode == "synthetic":
        scene = source.scene if isinstance(source, SyntheticSource) else SyntheticScene(camera.camera_id)
        backend: TrackingBackend = SyntheticBackend(
            scene,
            iou_threshold=config.tracking.iou,
            max_age=max_age,
        )
        logger.info("camera=%s backend=%s (synthetic)", camera.camera_id, backend.name)
        return backend

    if mode in {"auto", "ultralytics"}:
        try:
            backend = UltralyticsBackend(config.tracking, device=config.runtime.device)
            logger.info("camera=%s backend=%s", camera.camera_id, backend.name)
            return backend
        except Exception as exc:  # noqa: BLE001 - optional dependency / model download
            logger.warning(
                "camera=%s ultralytics backend unavailable (%s); using motion fallback.",
                camera.camera_id,
                exc,
            )

    backend = MockBackend(iou_threshold=config.tracking.iou, max_age=max_age)
    logger.info("camera=%s backend=%s", camera.camera_id, backend.name)
    return backend
