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
from vlzsreid.pipeline.draw import draw_tracks, encode_jpeg
from vlzsreid.pipeline.events import EventBus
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
    frames: int = 0
    active_tracks: int = 0
    total_tracks: int = 0
    width: int = 0
    height: int = 0
    last_ts: float = 0.0
    error: str | None = None


class RuntimeState:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jpegs: dict[str, bytes] = {}
        self._tracks: dict[str, list[dict]] = {}
        self._runtimes: dict[str, CameraRuntime] = {}

    def init_camera(self, camera: CameraConfig) -> None:
        with self._lock:
            self._runtimes.setdefault(
                camera.camera_id,
                CameraRuntime(camera_id=camera.camera_id, source_desc=camera.source),
            )

    def update(
        self,
        camera_id: str,
        jpeg: bytes,
        tracks: list[Track],
        *,
        fps: float,
        frames: int,
        total_tracks: int,
        width: int,
        height: int,
        last_ts: float,
    ) -> None:
        with self._lock:
            self._jpegs[camera_id] = jpeg
            self._tracks[camera_id] = [t.to_dict() for t in tracks]
            runtime = self._runtimes.setdefault(camera_id, CameraRuntime(camera_id=camera_id))
            runtime.fps = round(float(fps), 2)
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

    def get_jpeg(self, camera_id: str) -> bytes | None:
        with self._lock:
            return self._jpegs.get(camera_id)

    def tracks_snapshot(self) -> dict[str, list[dict]]:
        with self._lock:
            return {cid: [dict(t) for t in tracks] for cid, tracks in self._tracks.items()}

    def runtimes_snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                cid: {
                    "camera_id": rt.camera_id,
                    "source": rt.source_desc,
                    "backend": rt.backend,
                    "fps": rt.fps,
                    "frames": rt.frames,
                    "active_tracks": rt.active_tracks,
                    "total_tracks": rt.total_tracks,
                    "width": rt.width,
                    "height": rt.height,
                    "last_ts": round(rt.last_ts, 3),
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
    ):
        super().__init__(name=f"camera-{camera.camera_id}", daemon=True)
        self.camera = camera
        self.config = config
        self.state = state
        self.bus = bus
        self.stop_event = stop_event
        self.embedder = embedder
        self.gim = gim
        self.crop_selector = CropSelector(config.crop)
        self.tid = TIDCache(tau=float("inf"))

    def run(self) -> None:
        camera_id = self.camera.camera_id
        self.state.init_camera(self.camera)
        source = None
        try:
            force_synthetic = self.config.tracking.backend == "synthetic"
            source = open_source(self.camera, self.config.runtime, force_synthetic=force_synthetic)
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

            target_fps = max(0.5, float(self.config.runtime.target_fps))
            period = 1.0 / target_fps
            next_t = time.perf_counter()
            fps_ema = 0.0
            last_frame_time = time.perf_counter()
            total_tracks = 0

            while not self.stop_event.is_set():
                step = source.frame_step(target_fps) if self.config.runtime.frame_skip else 1
                for _ in range(max(0, step - 1)):
                    source.read()
                frame = source.read()
                if frame is None:
                    self.bus.publish({"type": "camera_done", "camera_id": camera_id})
                    break
                if self.camera.time_offset:
                    frame.timestamp += float(self.camera.time_offset)

                tracks, events = service.process(frame)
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

                if self.gim is not None and self.embedder is not None:
                    self._associate_identities(frame, tracks)

                now = time.perf_counter()
                dt = max(1e-6, now - last_frame_time)
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema <= 0 else 0.9 * fps_ema + 0.1 * inst_fps
                last_frame_time = now

                annotated = draw_tracks(
                    frame.image,
                    camera_id,
                    tracks,
                    fps=fps_ema,
                    backend=backend.name,
                    mode_label="GIM · global ID" if self.gim is not None else "M0 · tracking",
                )
                jpeg = encode_jpeg(annotated, quality=self.config.dashboard.jpeg_quality)
                self.state.update(
                    camera_id,
                    jpeg,
                    tracks,
                    fps=fps_ema,
                    frames=frame.frame_id,
                    total_tracks=total_tracks,
                    width=frame.width,
                    height=frame.height,
                    last_ts=frame.timestamp,
                )

                next_t += period
                sleep_for = next_t - time.perf_counter()
                if sleep_for > 0:
                    self.stop_event.wait(sleep_for)
                else:
                    next_t = time.perf_counter()

        except Exception as exc:  # noqa: BLE001 - surface pipeline failures on the dashboard
            logger.exception("camera=%s worker failed", camera_id)
            self.state.set_error(camera_id, str(exc))
            self.bus.publish({"type": "camera_error", "camera_id": camera_id, "error": str(exc)})
        finally:
            if source is not None:
                source.release()
            self.bus.publish({"type": "camera_offline", "camera_id": camera_id})

    def _associate_identities(self, frame, tracks: list[Track]) -> None:
        assert self.embedder is not None and self.gim is not None
        camera_id = self.camera.camera_id
        for track in tracks:
            cached = self.tid.get(camera_id, track.track_id, frame.timestamp)
            if cached is not None:
                track.global_id = cached
                if track.identity_state == "new":
                    track.identity_state = "confirmed"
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

    def start(self) -> None:
        if self.workers:
            return
        self.stop_event = threading.Event()
        self.started_at = time.time()
        for camera in self.config.cameras:
            worker = CameraWorker(
                camera,
                self.config,
                self.state,
                self.events,
                self.stop_event,
                embedder=self.embedder,
                gim=self.gim,
            )
            self.workers[camera.camera_id] = worker
            worker.start()

    def stop(self) -> None:
        self.stop_event.set()
        for worker in self.workers.values():
            worker.join(timeout=3.0)
        self.workers.clear()

    def get_jpeg(self, camera_id: str) -> bytes | None:
        return self.state.get_jpeg(camera_id)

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
                    "frames": runtime.get("frames", 0),
                    "active_tracks": runtime.get("active_tracks", 0),
                    "total_tracks": runtime.get("total_tracks", 0),
                    "width": runtime.get("width", 0),
                    "height": runtime.get("height", 0),
                    "last_ts": runtime.get("last_ts", 0.0),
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

    def identities_snapshot(self) -> list[dict[str, Any]]:
        return self.gim.identities_snapshot() if self.gim is not None else []

    def identity_stats(self) -> dict[str, Any]:
        if self.gim is None:
            return {"identities": 0, "active": 0, "lost": 0, "observations": 0}
        return self.gim.stats()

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
            "tile_fps": self.config.dashboard.tile_fps,
            "snapshot_fps": self.config.dashboard.snapshot_fps,
            "title": self.config.dashboard.title,
        }

    def events_since(self, seq: int, limit: int = 300) -> list[dict]:
        return self.events.since(seq, limit=limit)
