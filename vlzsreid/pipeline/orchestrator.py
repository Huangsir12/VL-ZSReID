from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from vlzsreid.core.config import AppConfig
from vlzsreid.core.types import CameraConfig, Track
from vlzsreid.embedding.base import Embedder, build_embedder
from vlzsreid.identity.gim import GlobalIdentityManager
from vlzsreid.identity.tid import TIDCache
from vlzsreid.identity.topology import Topology
from vlzsreid.io.video_source import open_source
from vlzsreid.pipeline.draw import draw_track_dicts, encode_jpeg, resize_frame
from vlzsreid.pipeline.events import EventBus
from vlzsreid.tracking.batch import BatchByteTrackBackend, SharedBatchYoloDetector
from vlzsreid.tracking.crop_selector import CropSelector
from vlzsreid.tracking.service import TrackingService
from vlzsreid.tracking.tracker import build_backend

logger = logging.getLogger(__name__)


@dataclass
class CameraRuntime:
    camera_id: str
    source_desc: str = ""
    backend: str = ""
    fps: float = 0.0
    decode_fps: float = 0.0
    decode_ts: float = 0.0
    gim_ms: float = 0.0
    frames: int = 0
    active_tracks: int = 0
    total_tracks: int = 0
    width: int = 0
    height: int = 0
    last_ts: float = 0.0
    display_fps: float = 0.0
    display_kBps: float = 0.0
    display_ts: float = 0.0
    error: str | None = None


class RuntimeState:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tracks: dict[str, list[dict]] = {}
        self._track_versions: dict[str, int] = {}
        self._runtimes: dict[str, CameraRuntime] = {}
        # Latest raw frame for detection and the "latest" display mode:
        # camera_id -> (image, timestamp, frame_id, width, height)
        self._raw: dict[str, tuple[Any, float, int, int, int]] = {}
        # Frame that produced the current track snapshot, for frame-exact
        # display: camera_id -> (image, timestamp, frame_id, width, height,
        # tracks, track_version).
        self._display_sources: dict[str, tuple[Any, float, int, int, int, list[dict], int]] = {}
        # On-demand JPEG with boxes burned in, keyed by camera_id ->
        # ((frame_id, track_version, max_width, quality), jpeg).
        # Only streamed/snapshot cameras encode.
        self._display_jpegs: dict[str, tuple[tuple[int, int, int, int], bytes]] = {}
        # Display-stream measurement windows: camera_id -> [window_start, frames].
        # Counts unique frame_ids, so repeated frames in exact mode do not
        # inflate the displayed FPS.
        self._display_windows: dict[str, list[float]] = {}
        self._display_last_frames: dict[str, int] = {}
        # Source decode measurement windows: camera_id -> [window_start, frames].
        self._decode_windows: dict[str, list[float]] = {}

    def init_camera(self, camera: CameraConfig) -> None:
        with self._lock:
            self._runtimes.setdefault(
                camera.camera_id,
                CameraRuntime(camera_id=camera.camera_id, source_desc=camera.source),
            )

    def update(
        self,
        camera_id: str,
        tracks: list[Track],
        *,
        fps: float,
        frames: int,
        total_tracks: int,
        width: int,
        height: int,
        last_ts: float,
        image: Any | None = None,
        gim_ms: float = 0.0,
    ) -> None:
        with self._lock:
            track_dicts = [t.to_dict() for t in tracks]
            version = self._track_versions.get(camera_id, 0) + 1
            self._tracks[camera_id] = track_dicts
            self._track_versions[camera_id] = version
            if image is not None:
                self._display_sources[camera_id] = (
                    image,
                    float(last_ts),
                    int(frames),
                    int(width),
                    int(height),
                    track_dicts,
                    version,
                )
            runtime = self._runtimes.setdefault(camera_id, CameraRuntime(camera_id=camera_id))
            runtime.fps = round(float(fps), 2)
            runtime.gim_ms = round(float(gim_ms), 1)
            runtime.frames = int(frames)
            runtime.active_tracks = len([t for t in tracks if t.state == "active"])
            runtime.total_tracks = int(total_tracks)
            runtime.width = int(width)
            runtime.height = int(height)
            runtime.last_ts = float(last_ts)
            runtime.error = None

    def set_error(self, camera_id: str, error: str) -> None:
        with self._lock:
            runtime = self._runtimes.setdefault(camera_id, CameraRuntime(camera_id=camera_id))
            runtime.error = error

    def set_backend(self, camera_id: str, backend: str, source_desc: str) -> None:
        with self._lock:
            runtime = self._runtimes.setdefault(camera_id, CameraRuntime(camera_id=camera_id))
            runtime.backend = backend
            runtime.source_desc = source_desc

    def get_jpeg(
        self,
        camera_id: str,
        *,
        max_width: int = 0,
        quality: int = 80,
        exact: bool = True,
    ) -> bytes | None:
        jpeg, _frame_id = self.get_display_jpeg(
            camera_id,
            max_width=max_width,
            quality=quality,
            exact=exact,
        )
        return jpeg

    def update_raw(self, camera_id: str, frame) -> None:
        with self._lock:
            self._raw[camera_id] = (
                frame.image,
                float(frame.timestamp),
                int(frame.frame_id),
                int(frame.width),
                int(frame.height),
            )

    def get_raw(self, camera_id: str):
        with self._lock:
            return self._raw.get(camera_id)

    def get_display_jpeg(
        self,
        camera_id: str,
        max_width: int,
        quality: int,
        exact: bool = True,
    ) -> tuple[bytes | None, int]:
        """Encode a display frame with boxes burned in.

        ``exact=True`` uses the frame that produced the current track snapshot,
        so the boxes and the image are the same frame by construction; the
        whole display is delayed by the inference latency.  ``exact=False``
        uses the newest raw frame and the newest boxes (lower latency, but the
        boxes can be 1-2 frames behind the video).
        """
        with self._lock:
            source = self._display_sources.get(camera_id) if exact else None
            if source is not None:
                image, _ts, frame_id, _frame_w, _frame_h, tracks, version = source
            else:
                raw = self._raw.get(camera_id)
                if raw is None:
                    return None, -1
                image, _ts, frame_id, _frame_w, _frame_h = raw
                tracks = list(self._tracks.get(camera_id, []))
                version = self._track_versions.get(camera_id, 0)
            key = (frame_id, version, int(max_width), int(quality))
            cached = self._display_jpegs.get(camera_id)
            if cached is not None and cached[0] == key:
                return cached[1], frame_id

        resized, scale = resize_frame(image, max_width=max_width)
        if tracks:
            resized = draw_track_dicts(resized, camera_id, tracks, scale=scale, header=False)
        jpeg = encode_jpeg(resized, quality=quality)

        with self._lock:
            cached = self._display_jpegs.get(camera_id)
            if cached is None or key >= cached[0]:
                self._display_jpegs[camera_id] = (key, jpeg)
        return jpeg, frame_id

    def note_decode_frame(self, camera_id: str) -> None:
        """Measure how many source frames the reader actually decodes per second."""
        now = time.time()
        with self._lock:
            runtime = self._runtimes.setdefault(camera_id, CameraRuntime(camera_id=camera_id))
            window = self._decode_windows.setdefault(camera_id, [now, 0.0])
            window[1] += 1.0
            elapsed = now - window[0]
            if elapsed >= 1.0:
                runtime.decode_fps = round(window[1] / elapsed, 1)
                runtime.decode_ts = now
                self._decode_windows[camera_id] = [now, 0.0]

    def note_display_frame(self, camera_id: str, frame_id: int, nbytes: int = 0) -> None:
        """Measure unique displayed frames and JPEG bandwidth per second.

        In ``box_sync=exact`` mode the endpoint may re-send the last detection
        frame while waiting for the next one; counting frame_ids prevents that
        from being reported as 25 FPS content.
        """
        now = time.time()
        frame_id = int(frame_id)
        with self._lock:
            runtime = self._runtimes.setdefault(camera_id, CameraRuntime(camera_id=camera_id))
            window = self._display_windows.setdefault(camera_id, [now, 0.0, 0.0])
            window[2] += float(nbytes)
            if self._display_last_frames.get(camera_id, -1) != frame_id:
                self._display_last_frames[camera_id] = frame_id
                window[1] += 1.0
            elapsed = now - window[0]
            if elapsed >= 1.0:
                runtime.display_fps = round(window[1] / elapsed, 1)
                runtime.display_kBps = round(window[2] / 1024.0 / elapsed, 1)
                runtime.display_ts = now
                self._display_windows[camera_id] = [now, 0.0, 0.0]

    def tracks_snapshot(self) -> dict[str, list[dict]]:
        with self._lock:
            return {cid: [dict(t) for t in tracks] for cid, tracks in self._tracks.items()}

    def runtimes_snapshot(self) -> dict[str, dict[str, Any]]:
        now = time.time()
        with self._lock:
            return {
                cid: {
                    "camera_id": rt.camera_id,
                    "source": rt.source_desc,
                    "backend": rt.backend,
                    "fps": rt.fps,
                    "decode_fps": round(rt.decode_fps, 1) if now - rt.decode_ts <= 2.0 else 0.0,
                    "gim_ms": rt.gim_ms,
                    "frames": rt.frames,
                    "active_tracks": rt.active_tracks,
                    "total_tracks": rt.total_tracks,
                    "width": rt.width,
                    "height": rt.height,
                    "last_ts": round(rt.last_ts, 3),
                    # Only report a live measurement; no viewer means no stream.
                    "display_fps": round(rt.display_fps, 1) if now - rt.display_ts <= 2.0 else 0.0,
                    "display_kBps": round(rt.display_kBps, 1) if now - rt.display_ts <= 2.0 else 0.0,
                    "error": rt.error,
                }
                for cid, rt in self._runtimes.items()
            }


class CameraWorker(threading.Thread):
    def __init__(
        self,
        camera: CameraConfig,
        config: AppConfig,
        state: RuntimeState,
        bus: EventBus,
        stop_event: threading.Event,
        embedder: Embedder | None = None,
        gim: GlobalIdentityManager | None = None,
        batch_detector: SharedBatchYoloDetector | None = None,
    ):
        super().__init__(name=f"camera-{camera.camera_id}", daemon=True)
        self.camera = camera
        self.config = config
        self.state = state
        self.bus = bus
        self.stop_event = stop_event
        self.embedder = embedder
        self.gim = gim
        self.batch_detector = batch_detector
        self.crop_selector = CropSelector(config.crop)
        self.tid = TIDCache(tau=float("inf"))
        self._latest_frame = None
        self._latest_frame_lock = threading.Lock()
        self._source_done = threading.Event()

    def run(self) -> None:
        camera_id = self.camera.camera_id
        self.state.init_camera(self.camera)
        source = None
        reader: threading.Thread | None = None
        try:
            force_synthetic = self.config.tracking.backend == "synthetic"
            source = open_source(self.camera, self.config.runtime, force_synthetic=force_synthetic)
            if self.batch_detector is not None and not source.is_synthetic:
                try:
                    backend = BatchByteTrackBackend(
                        camera_id,
                        self.batch_detector,
                        self.config.tracking,
                        frame_rate=float(self.config.runtime.target_fps),
                    )
                    logger.info(
                        "camera=%s backend=%s (shared batch detector)",
                        camera_id,
                        backend.name,
                    )
                except Exception as exc:  # noqa: BLE001 - optional tracker wiring
                    logger.warning(
                        "camera=%s batch tracker unavailable (%s); using per-camera backend.",
                        camera_id,
                        exc,
                    )
                    backend = build_backend(source, self.camera, self.config)
            else:
                backend = build_backend(source, self.camera, self.config)
            self.state.set_backend(camera_id, backend.name, source.source_desc)
            service = TrackingService(camera_id, backend, max_age=self.config.tracking.max_age)
            self.bus.publish(
                {
                    "type": "camera_online",
                    "camera_id": camera_id,
                    "backend": backend.name,
                    "source": source.source_desc,
                }
            )

            reader = threading.Thread(
                target=self._read_loop,
                args=(source,),
                name=f"reader-{camera_id}",
                daemon=True,
            )
            reader.start()
            self._detect_loop(service, backend)

        except Exception as exc:  # noqa: BLE001 - surface pipeline failures on the dashboard
            logger.exception("camera=%s worker failed", camera_id)
            self.state.set_error(camera_id, str(exc))
            self.bus.publish({"type": "camera_error", "camera_id": camera_id, "error": str(exc)})
        finally:
            if reader is not None:
                reader.join(timeout=1.0)
            if source is not None:
                source.release()
            self.bus.publish({"type": "camera_offline", "camera_id": camera_id})

    def _read_loop(self, source) -> None:
        """Decode at the source frame rate and publish the latest raw frame.

        Pacing is anchored to an absolute wall-clock schedule, so a slow
        detection/encode stage cannot cumulatively slow the video down: if the
        reader falls behind, it skips the sleep and catches up.  The display
        stream samples the latest frame at ``dashboard.display_fps``.
        """
        camera_id = self.camera.camera_id
        display_fps = max(1.0, float(self.config.dashboard.display_fps))
        read_fps = float(getattr(source, "fps", 0.0) or 0.0)
        if not (1.0 <= read_fps <= 120.0):
            read_fps = display_fps
        base_frame_id: int | None = None
        start_t = time.perf_counter()
        try:
            while not self.stop_event.is_set():
                frame = source.read()
                if frame is None:
                    self.bus.publish({"type": "camera_done", "camera_id": camera_id})
                    break
                now = time.perf_counter()
                if base_frame_id is None:
                    base_frame_id = int(frame.frame_id)
                    start_t = now
                if self.camera.time_offset:
                    frame.timestamp += float(self.camera.time_offset)
                with self._latest_frame_lock:
                    self._latest_frame = frame
                self.state.update_raw(camera_id, frame)
                self.state.note_decode_frame(camera_id)

                # Wall-clock due time for this source frame.  Negative means we
                # are behind and should read the next frame immediately.
                due = start_t + (int(frame.frame_id) - base_frame_id) / read_fps
                sleep_for = due - time.perf_counter()
                if sleep_for > 0:
                    self.stop_event.wait(sleep_for)
        except Exception as exc:  # noqa: BLE001
            logger.exception("camera=%s reader failed", camera_id)
            self.state.set_error(camera_id, str(exc))
            self.bus.publish({"type": "camera_error", "camera_id": camera_id, "error": str(exc)})
        finally:
            self._source_done.set()

    def _detect_loop(self, service: TrackingService, backend) -> None:
        camera_id = self.camera.camera_id
        target_fps = max(0.5, float(self.config.runtime.target_fps))
        period = 1.0 / target_fps
        next_t = time.perf_counter()
        fps_ema = 0.0
        gim_ema_ms = 0.0
        gim_interval = (
            1.0 / max(0.1, float(self.config.gim.associate_fps))
            if self.gim is not None
            else 0.0
        )
        last_gim_assoc = 0.0
        last_frame_time = time.perf_counter()
        total_tracks = 0
        last_frame_id = -1
        failures = 0
        paced_by_detector = bool(getattr(backend, "paced_by_detector", False))

        while not self.stop_event.is_set():
            with self._latest_frame_lock:
                frame = self._latest_frame
            if frame is None or frame.frame_id == last_frame_id:
                if self._source_done.is_set():
                    break
                self.stop_event.wait(min(period, 0.02))
                continue
            last_frame_id = frame.frame_id

            try:
                tracks, events = service.process(frame)
                failures = 0
            except Exception as exc:  # noqa: BLE001 - keep the reader/display alive
                if self.stop_event.is_set():
                    break
                failures += 1
                logger.exception("camera=%s tracking failed (%d)", camera_id, failures)
                self.state.set_error(camera_id, str(exc))
                self.bus.publish(
                    {"type": "camera_error", "camera_id": camera_id, "error": str(exc)}
                )
                if failures >= 20:
                    logger.error("camera=%s stopping after repeated tracking failures", camera_id)
                    break
                self.stop_event.wait(0.2)
                continue

            for event in events:
                event_type = event.get("type")
                if event_type == "track_started":
                    total_tracks += 1
                if event_type == "track_ended":
                    track_id = int(event.get("track", {}).get("track_id", -1))
                    if self.gim is not None and track_id >= 0:
                        self.gim.on_track_end(camera_id, track_id)
                    if track_id >= 0:
                        self.tid.remove(camera_id, track_id)
                        self.crop_selector.remove(camera_id, track_id)
                self.bus.publish(event)

            gim_start = time.perf_counter()
            if self.gim is not None and self.embedder is not None:
                allow_new = (gim_start - last_gim_assoc) >= gim_interval
                if allow_new:
                    last_gim_assoc = gim_start
                self._associate_identities(frame, tracks, allow_new=allow_new)
            gim_ms = (time.perf_counter() - gim_start) * 1000.0
            gim_ema_ms = gim_ms if gim_ema_ms <= 0 else 0.9 * gim_ema_ms + 0.1 * gim_ms

            now = time.perf_counter()
            dt = max(1e-6, now - last_frame_time)
            inst_fps = 1.0 / dt
            fps_ema = inst_fps if fps_ema <= 0 else 0.9 * fps_ema + 0.1 * inst_fps
            last_frame_time = now

            self.state.update(
                camera_id,
                tracks,
                fps=fps_ema,
                frames=frame.frame_id,
                total_tracks=total_tracks,
                width=frame.width,
                height=frame.height,
                last_ts=frame.timestamp,
                image=frame.image,
                gim_ms=gim_ema_ms,
            )

            if not paced_by_detector:
                next_t += period
                sleep_for = next_t - time.perf_counter()
                if sleep_for > 0:
                    self.stop_event.wait(sleep_for)
                else:
                    next_t = time.perf_counter()
            # With the shared batch detector, the detector thread owns the
            # cadence; sleeping here would desynchronise the camera loops.

    def _associate_identities(self, frame, tracks: list[Track], *, allow_new: bool = True) -> None:
        assert self.embedder is not None and self.gim is not None
        camera_id = self.camera.camera_id
        for track in tracks:
            cached = self.tid.get(camera_id, track.track_id, frame.timestamp)
            if cached is not None:
                track.global_id = cached
                if track.identity_state == "new":
                    track.identity_state = "confirmed"
                continue
            if not allow_new:
                continue
            if track.state != "active":
                continue

            candidate = self.crop_selector.add(
                camera_id,
                track.track_id,
                frame,
                track.bbox,
                track.score,
            )
            if candidate is None:
                continue

            try:
                embedding = self.embedder.encode_images([candidate.crop])[0]
                result = self.gim.associate(
                    camera_id=camera_id,
                    track_id=track.track_id,
                    timestamp=frame.timestamp,
                    embedding=embedding,
                    bbox=track.bbox,
                )
            except Exception as exc:  # noqa: BLE001 - one bad crop should not kill the camera
                logger.warning(
                    "identity association failed camera=%s track=%s: %s",
                    camera_id,
                    track.track_id,
                    exc,
                )
                continue

            track.global_id = result.global_id
            track.identity_state = "confirming" if result.state == "confirming" else "confirmed"
            self.tid.put(camera_id, track.track_id, result.global_id, frame.timestamp)
            self.bus.publish(
                {
                    "type": f"identity_{result.state}",
                    "ts": time.time(),
                    "frame_ts": round(float(frame.timestamp), 3),
                    "camera_id": camera_id,
                    "track": track.to_dict(),
                    "global_id": result.global_id,
                    "state": result.state,
                    "score": round(float(result.score), 4),
                    "score_parts": result.score_parts,
                    "source": result.source,
                    "latency_ms": round(float(result.latency_ms), 2),
                    "candidates": result.candidates,
                }
            )


class Orchestrator:
    def __init__(self, config: AppConfig):
        self.config = config
        self.state = RuntimeState()
        self.events = EventBus()
        self.stop_event = threading.Event()
        self.workers: dict[str, CameraWorker] = {}
        self.started_at = time.time()
        self.topology: Topology | None = None
        self.embedder: Embedder | None = None
        self.gim: GlobalIdentityManager | None = None
        self.batch_detector: SharedBatchYoloDetector | None = None
        if config.gim.enabled:
            self.topology = Topology(config.cameras, config.topology)
            self.embedder = build_embedder(config.embedding)
            self.gim = GlobalIdentityManager(config.gim, self.topology, dim=self.embedder.dim)
            logger.info(
                "GIM enabled: embedder=%s dim=%d identities=%d",
                self.embedder.name,
                self.embedder.dim,
                len(self.gim.records),
            )

    def _batch_detection_enabled(self) -> bool:
        if not bool(self.config.tracking.batch):
            return False
        if self.config.tracking.backend not in {"auto", "ultralytics"}:
            return False
        return any(not camera.is_synthetic for camera in self.config.cameras)

    def start(self) -> None:
        if self.workers:
            return
        self.stop_event = threading.Event()
        self.started_at = time.time()
        self.batch_detector = None
        if self._batch_detection_enabled():
            expected = len([camera for camera in self.config.cameras if not camera.is_synthetic])
            try:
                self.batch_detector = SharedBatchYoloDetector(
                    self.config.tracking,
                    self.config.runtime.device,
                    expected_cameras=expected,
                    target_fps=float(self.config.runtime.target_fps),
                )
                self.batch_detector.start()
            except Exception:  # noqa: BLE001 - fall back to per-camera backends
                logger.exception(
                    "shared batch detector unavailable; falling back to per-camera detection"
                )
                self.batch_detector = None

        for camera in self.config.cameras:
            worker = CameraWorker(
                camera,
                self.config,
                self.state,
                self.events,
                self.stop_event,
                embedder=self.embedder,
                gim=self.gim,
                batch_detector=self.batch_detector,
            )
            self.workers[camera.camera_id] = worker
            worker.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.batch_detector is not None:
            self.batch_detector.stop()
            self.batch_detector = None
        for worker in self.workers.values():
            worker.join(timeout=3.0)
        self.workers.clear()

    def get_jpeg(self, camera_id: str) -> bytes | None:
        dashboard = self.config.dashboard
        return self.state.get_jpeg(
            camera_id,
            max_width=int(dashboard.display_width),
            quality=int(dashboard.jpeg_quality),
            exact=dashboard.box_sync == "exact",
        )

    def cameras_snapshot(self) -> list[dict[str, Any]]:
        runtimes = self.state.runtimes_snapshot()
        cameras = []
        for camera in self.config.cameras:
            runtime = runtimes.get(camera.camera_id, {})
            cameras.append(
                {
                    "camera_id": camera.camera_id,
                    "config_source": camera.source,
                    "source": runtime.get("source", camera.source),
                    "backend": runtime.get("backend", ""),
                    "location": camera.location,
                    "fps": runtime.get("fps", 0.0),
                    "decode_fps": runtime.get("decode_fps", 0.0),
                    "gim_ms": runtime.get("gim_ms", 0.0),
                    "frames": runtime.get("frames", 0),
                    "active_tracks": runtime.get("active_tracks", 0),
                    "total_tracks": runtime.get("total_tracks", 0),
                    "width": runtime.get("width", 0),
                    "height": runtime.get("height", 0),
                    "last_ts": runtime.get("last_ts", 0.0),
                    "display_fps": runtime.get("display_fps", 0.0),
                    "display_kBps": runtime.get("display_kBps", 0.0),
                    "error": runtime.get("error"),
                }
            )
        return cameras

    def tracks_snapshot(self) -> list[dict[str, Any]]:
        flat: list[dict[str, Any]] = []
        for camera_id, tracks in self.state.tracks_snapshot().items():
            for track in tracks:
                item = dict(track)
                item["camera_id"] = camera_id
                flat.append(item)
        return flat

    def get_display_jpeg(self, camera_id: str) -> tuple[bytes | None, int]:
        dashboard = self.config.dashboard
        return self.state.get_display_jpeg(
            camera_id,
            max_width=int(dashboard.display_width),
            quality=int(dashboard.display_quality),
            exact=dashboard.box_sync == "exact",
        )

    def note_display_frame(self, camera_id: str, frame_id: int, nbytes: int = 0) -> None:
        self.state.note_display_frame(camera_id, frame_id, nbytes)

    def identities_snapshot(self) -> list[dict[str, Any]]:
        return self.gim.identities_snapshot() if self.gim is not None else []

    def identity_stats(self) -> dict[str, Any]:
        if self.gim is None:
            return {"identities": 0, "active": 0, "lost": 0, "observations": 0}
        return self.gim.stats()

    def batch_stats(self) -> dict[str, Any] | None:
        return self.batch_detector.stats() if self.batch_detector is not None else None

    def metrics_snapshot(self) -> dict[str, Any]:
        cameras = self.cameras_snapshot()
        active = sum(c.get("active_tracks", 0) for c in cameras)
        frames = sum(c.get("frames", 0) for c in cameras)
        fps_values = [c["fps"] for c in cameras if c.get("fps", 0) > 0]
        identity_stats = self.identity_stats()
        return {
            "uptime_s": round(time.time() - self.started_at, 1),
            "cameras": len(cameras),
            "online_cameras": len([c for c in cameras if not c.get("error")]),
            "frames": frames,
            "active_tracks": active,
            "identities": identity_stats["identities"],
            "active_identities": identity_stats["active"],
            "avg_fps": round(sum(fps_values) / len(fps_values), 2) if fps_values else 0.0,
            "events": self.events.last_seq,
            "started": bool(self.workers),
        }

    def dashboard_snapshot(self) -> dict[str, Any]:
        return {
            "cameras": self.cameras_snapshot(),
            "tracks": self.tracks_snapshot(),
            "identities": self.identities_snapshot(),
            "identity_stats": self.identity_stats(),
            "metrics": self.metrics_snapshot(),
            "topology": self.topology.describe() if self.topology is not None else [],
            "embedder": self.embedder.name if self.embedder is not None else None,
            "batch": self.batch_stats(),
            "tile_fps": self.config.dashboard.tile_fps,
            "snapshot_fps": self.config.dashboard.snapshot_fps,
            "display_target_fps": self.config.dashboard.display_fps,
            "display_width": self.config.dashboard.display_width,
            "box_sync": self.config.dashboard.box_sync,
            "title": self.config.dashboard.title,
        }

    def events_since(self, seq: int, limit: int = 300) -> list[dict]:
        return self.events.since(seq, limit=limit)
