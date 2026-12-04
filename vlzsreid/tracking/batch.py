from __future__ import annotations

import inspect
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from vlzsreid.core.config import TrackingConfig
from vlzsreid.core.types import Detection, Frame, TrackObservation

logger = logging.getLogger(__name__)


@dataclass
class _DetectionRequest:
    camera_id: str
    image: np.ndarray
    timestamp: float
    done: threading.Event = field(default_factory=threading.Event)
    detections: list[Detection] = field(default_factory=list)
    error: str | None = None


class BatchDetectionScheduler:
    """Collect the latest frame from each camera and run one batched inference.

    Camera detection loops block in :meth:`submit`; the scheduler releases one
    result per camera for the same batch.  The scheduler also owns the cadence:
    camera loops must not sleep separately, otherwise their submit times drift
    and the batch degenerates to one frame per call.
    """

    def __init__(
        self,
        predict_fn: Callable[[list[np.ndarray]], list[list[Detection]]],
        *,
        target_fps: float,
        expected_cameras: int,
        gather_s: float = 0.02,
        submit_timeout_s: float = 60.0,
    ):
        self._predict_fn = predict_fn
        self._target_fps = max(1.0, float(target_fps))
        self._period = 1.0 / self._target_fps
        self._expected = max(1, int(expected_cameras))
        self._gather_s = max(0.0, float(gather_s))
        self._submit_timeout_s = max(1.0, float(submit_timeout_s))
        self._cond = threading.Condition()
        self._pending: dict[str, _DetectionRequest] = {}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="batch-detector", daemon=True)
        self._next_tick = time.perf_counter()
        self.batches = 0
        self.last_batch_size = 0
        self.last_infer_s = 0.0
        self._batch_times: list[float] = []

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            for request in self._pending.values():
                request.error = "batch detector stopped"
                request.done.set()
            self._pending.clear()
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def snapshot(self) -> dict:
        with self._cond:
            if len(self._batch_times) >= 2:
                span = self._batch_times[-1] - self._batch_times[0]
                batch_fps = (len(self._batch_times) - 1) / span if span > 1e-6 else 0.0
            else:
                batch_fps = 0.0
            return {
                "batches": int(self.batches),
                "last_batch_size": int(self.last_batch_size),
                "batch_fps": round(float(batch_fps), 2),
                "infer_ms": round(float(self.last_infer_s) * 1000.0, 1),
            }

    def submit(self, camera_id: str, image: np.ndarray, timestamp: float) -> list[Detection]:
        request = _DetectionRequest(camera_id=camera_id, image=image, timestamp=float(timestamp))
        with self._cond:
            if self._stop.is_set():
                raise RuntimeError("batch detector stopped")
            previous = self._pending.get(camera_id)
            if previous is not None:
                # Should not happen: one detection loop owns one camera and
                # blocks until its request is served.
                previous.error = "superseded by a newer request"
                previous.done.set()
            self._pending[camera_id] = request
            self._cond.notify()
        if not request.done.wait(self._submit_timeout_s):
            raise TimeoutError(
                f"batch detector timed out for camera={camera_id} after {self._submit_timeout_s:.1f}s"
            )
        if request.error:
            raise RuntimeError(request.error)
        return request.detections

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._cond:
                while not self._pending and not self._stop.is_set():
                    self._cond.wait(0.5)
                if self._stop.is_set():
                    break

                # Camera loops are released together, so their next submissions
                # should land within a few milliseconds.  Wait briefly for the
                # rest, but never longer than the gather window.
                deadline = time.perf_counter() + self._gather_s
                while len(self._pending) < self._expected and not self._stop.is_set():
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        break
                    self._cond.wait(remaining)
                requests = list(self._pending.values())
                self._pending.clear()

            images = [request.image for request in requests]
            infer_start = time.perf_counter()
            try:
                results = self._predict_fn(images)
                if len(results) != len(requests):
                    raise RuntimeError(
                        f"batch detector returned {len(results)} results for {len(requests)} images"
                    )
                for request, detections in zip(requests, results):
                    request.detections = detections
            except Exception as exc:  # noqa: BLE001 - propagate to every waiting camera
                logger.exception("batch inference failed for %d camera frames", len(requests))
                for request in requests:
                    request.error = str(exc)
            finally:
                self.last_infer_s = time.perf_counter() - infer_start
                now = time.perf_counter()
                self._batch_times.append(now)
                if len(self._batch_times) > 50:
                    self._batch_times.pop(0)
                for request in requests:
                    request.done.set()
                self.batches += 1
                self.last_batch_size = len(requests)

            self._next_tick += self._period
            sleep_for = self._next_tick - time.perf_counter()
            if sleep_for > 0:
                self._stop.wait(sleep_for)
            else:
                # Do not accumulate a backlog when inference is slower than the
                # target rate; the dashboard will show the real FPS.
                self._next_tick = time.perf_counter()


class SharedBatchYoloDetector:
    """One YOLO model shared by all cameras, inferring one batch per tick."""

    name = "yolo11_batch_bytetrack"

    def __init__(
        self,
        tracking: TrackingConfig,
        device: str = "auto",
        *,
        expected_cameras: int,
        target_fps: float,
    ):
        from ultralytics import YOLO  # lazy import: optional dependency

        if device == "auto":
            import torch

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = str(device)
        self._tracking = tracking
        self._model = YOLO(tracking.detector)
        if self.device != "cpu":
            self._model.to(self.device)
        self.scheduler = BatchDetectionScheduler(
            self._predict,
            target_fps=target_fps,
            expected_cameras=expected_cameras,
            # Camera loops finish their ByteTrack/GIM work at slightly different
            # times; waiting up to half a 25 FPS period keeps the batch full.
            gather_s=0.02,
        )
        logger.info(
            "shared batch detector model=%s device=%s expected_cameras=%d target_fps=%.1f imgsz=%d",
            tracking.detector,
            self.device,
            expected_cameras,
            target_fps,
            tracking.imgsz,
        )

    def start(self) -> None:
        self.scheduler.start()

    def stop(self) -> None:
        self.scheduler.stop()

    def submit(self, camera_id: str, image: np.ndarray, timestamp: float) -> list[Detection]:
        return self.scheduler.submit(camera_id, image, timestamp)

    def stats(self) -> dict:
        stats = self.scheduler.snapshot()
        stats["device"] = self.device
        stats["expected_cameras"] = self.scheduler._expected
        return stats

    def _predict(self, images: list[np.ndarray]) -> list[list[Detection]]:
        results = self._model.predict(
            source=images,
            imgsz=int(self._tracking.imgsz),
            conf=float(self._tracking.conf),
            iou=float(self._tracking.iou),
            classes=list(self._tracking.classes),
            device=self.device,
            verbose=False,
            stream=False,
            batch=len(images),
        )
        if not isinstance(results, list):
            results = list(results)
        output: list[list[Detection]] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                output.append([])
                continue
            xyxy = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy()
            output.append(
                [
                    Detection(
                        bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                        score=float(conf),
                        class_id=int(cls),
                    )
                    for box, conf, cls in zip(xyxy, confs, classes)
                ]
            )
        return output


class _TrackerDetections:
    """Minimal numpy-backed results object accepted by Ultralytics BYTETracker.

    Ultralytics 8.3 reads ``.xywh/.conf/.cls``; 8.4 additionally applies boolean
    masks to the results object.  Both are supported here without importing the
    much heavier ``Boxes`` container.
    """

    __slots__ = ("xywh", "conf", "cls")

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray):
        self.xywh = np.asarray(xywh, dtype=np.float32)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.asarray(cls, dtype=np.float32)

    def __len__(self) -> int:
        return int(self.conf.shape[0])

    def __getitem__(self, index) -> "_TrackerDetections":
        return _TrackerDetections(self.xywh[index], self.conf[index], self.cls[index])


def make_bytetrack(tracker_config: str, frame_rate: float):
    """Create a per-camera ByteTrack tracker with version-compatible wiring."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    cfg_path = check_yaml(tracker_config)
    try:
        from ultralytics.utils import YAML

        cfg_dict = YAML.load(cfg_path)
    except (ImportError, AttributeError):
        from ultralytics.utils import yaml_load

        cfg_dict = yaml_load(cfg_path)
    args = IterableSimpleNamespace(**cfg_dict)
    if "frame_rate" in inspect.signature(BYTETracker.__init__).parameters:
        return BYTETracker(args, frame_rate=int(round(frame_rate)))
    return BYTETracker(args)


class BatchByteTrackBackend:
    """Per-camera ByteTrack fed by the shared batched detector.

    The shared detector owns the cadence; ``paced_by_detector`` tells the
    camera worker not to sleep independently, which would desynchronise the
    batch.
    """

    name = "yolo11_batch_bytetrack"
    paced_by_detector = True

    def __init__(
        self,
        camera_id: str,
        detector: SharedBatchYoloDetector,
        tracking: TrackingConfig,
        frame_rate: float,
    ):
        self.camera_id = camera_id
        self.detector = detector
        self._tracker = make_bytetrack(tracking.tracker, frame_rate)

    def process(self, frame: Frame) -> list[TrackObservation]:
        detections = self.detector.submit(self.camera_id, frame.image, frame.timestamp)
        tracker_input = self._to_tracker_input(detections)
        tracks = self._tracker.update(tracker_input, frame.image)
        if tracks is None or len(tracks) == 0:
            return []
        observations: list[TrackObservation] = []
        for row in np.asarray(tracks):
            if len(row) < 8:
                continue
            observations.append(
                TrackObservation(
                    track_id=int(row[4]),
                    bbox=(float(row[0]), float(row[1]), float(row[2]), float(row[3])),
                    score=float(row[5]),
                )
            )
        return observations

    @staticmethod
    def _to_tracker_input(detections: list[Detection]) -> _TrackerDetections:
        if not detections:
            return _TrackerDetections(
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
            )
        xyxy = np.asarray([d.bbox for d in detections], dtype=np.float32)
        width = np.maximum(1e-3, xyxy[:, 2] - xyxy[:, 0])
        height = np.maximum(1e-3, xyxy[:, 3] - xyxy[:, 1])
        xywh = np.stack(
            [xyxy[:, 0] + width / 2.0, xyxy[:, 1] + height / 2.0, width, height],
            axis=1,
        )
        return _TrackerDetections(
            xywh,
            np.asarray([d.score for d in detections], dtype=np.float32),
            np.asarray([d.class_id for d in detections], dtype=np.float32),
        )

    def reset(self) -> None:
        reset = getattr(self._tracker, "reset", None)
        if reset is not None:
            reset()
