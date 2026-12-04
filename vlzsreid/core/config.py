from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .types import CameraConfig

VALID_TRACKING_BACKENDS = {"auto", "synthetic", "ultralytics", "mock"}


@dataclass
class RuntimeConfig:
    device: str = "auto"
    target_fps: float = 10.0
    loop: bool = False
    synthetic_fallback: bool = True
    frame_skip: bool = True
    # FFmpeg decoder threads per camera.  1-2 avoids oversubscription when six
    # 1440p streams decode concurrently.
    decode_threads: int = 1


@dataclass
class TrackingConfig:
    backend: str = "auto"
    detector: str = "yolo11n.pt"
    tracker: str = "bytetrack.yaml"
    conf: float = 0.35
    iou: float = 0.3
    classes: list[int] = field(default_factory=lambda: [0])
    max_age: int = 30
    min_hits: int = 1
    crop_policy: str = "best_after_k"
    crop_k: int = 5
    # One shared YOLO model, one inference call for all camera frames.
    batch: bool = True
    imgsz: int = 640


@dataclass
class DashboardConfig:
    host: str = "0.0.0.0"
    port: int = 6006
    tile_fps: float = 10.0
    snapshot_fps: float = 3.0
    # Display stream for selected cameras (boxes are burned in server-side).
    display_fps: float = 25.0
    display_width: int = 960
    display_quality: int = 80
    # exact: draw boxes on the detection frame itself (frame-exact alignment,
    #         display is delayed by the inference latency)
    # latest: draw the newest boxes on the newest raw frame (lower latency,
    #         boxes can lag the video by 1-2 frames)
    box_sync: str = "exact"  # exact | latest
    jpeg_quality: int = 80
    title: str = "VL-ZSReID"


@dataclass
class EmbeddingConfig:
    backend: str = "mock"  # mock | clip | auto
    model: str = "openai/clip-vit-base-patch32"
    device: str = "auto"
    batch_size: int = 8
    allow_mock: bool = True
    head_checkpoint: str | None = None
    # transformers>=5 prefers model.safetensors for repo ids; set False when the
    # local cache only has pytorch_model.bin.
    use_safetensors: bool | None = None
    local_files_only: bool = False


@dataclass
class CropConfig:
    policy: str = "best_after_k"  # first | best_after_k | best_of_track
    k: int = 5
    margin: float = 0.08
    min_size: int = 32


@dataclass
class TopologyConfig:
    enabled: bool = True
    auto_line: bool = True
    line_distance_m: float = 10.0
    line_time_min: float = -40.0
    line_time_max: float = 40.0
    line_sigma_s: float = 20.0
    unknown_max_gap_s: float = 300.0
    unknown_sigma_s: float = 60.0
    same_camera_max_gap_s: float = 120.0
    mu_s: float = 5.0
    sigma_s: float = 5.0
    time_slack_s: float = 5.0
    edges: list[dict] = field(default_factory=list)


@dataclass
class GIMConfig:
    enabled: bool = True
    candidate_k: int = 64
    tau_accept: float = 0.78
    tau_uncertain: float = 0.68
    tau_new: float = 0.55
    margin: float = 0.02
    identity_ttl_s: float = 900.0
    ema_alpha: float = 0.8
    max_time_gap_s: float = 300.0
    allow_concurrent_cameras: bool = True
    score_mode: str = "appearance_kernel"  # appearance_kernel | full_vector
    name_prefix: str = "P"
    # New-track crop collection / CLIP / GIM runs at this rate, independent of
    # the 25 FPS detector.  Cached TID hits are still applied every frame.
    associate_fps: float = 5.0


@dataclass
class AppConfig:
    runtime: RuntimeConfig
    tracking: TrackingConfig
    dashboard: DashboardConfig
    cameras: list[CameraConfig]
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    gim: GIMConfig = field(default_factory=GIMConfig)
    config_path: Path | None = None

    @property
    def camera_ids(self) -> list[str]:
        return [c.camera_id for c in self.cameras]

    def camera(self, camera_id: str) -> CameraConfig:
        for cam in self.cameras:
            if cam.camera_id == camera_id:
                return cam
        raise KeyError(camera_id)


def _tuple_or_none(value: Any, cast=float) -> tuple | None:
    if value is None:
        return None
    return tuple(cast(v) for v in value)


def _dataclass_from_raw(cls, raw: dict[str, Any] | None):
    raw = raw or {}
    allowed = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in raw.items() if k in allowed})


def _resolve_source(source: str, base_dir: Path) -> str:
    if source.startswith(("synthetic:", "rtsp://", "rtmp://", "http://", "https://")):
        return source
    path = Path(source)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return str(path)


def load_config(path: str | Path) -> AppConfig:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    runtime = _dataclass_from_raw(RuntimeConfig, raw.get("runtime"))
    tracking = _dataclass_from_raw(TrackingConfig, raw.get("tracking"))
    dashboard = _dataclass_from_raw(DashboardConfig, raw.get("dashboard"))
    embedding = _dataclass_from_raw(EmbeddingConfig, raw.get("embedding"))
    crop = _dataclass_from_raw(CropConfig, raw.get("crop"))
    topology = _dataclass_from_raw(TopologyConfig, raw.get("topology"))
    gim = _dataclass_from_raw(GIMConfig, raw.get("gim"))

    if embedding.backend not in {"mock", "clip", "auto"}:
        raise ValueError(f"embedding.backend must be mock|clip|auto, got {embedding.backend!r}")
    if isinstance(embedding.use_safetensors, str):
        value = embedding.use_safetensors.strip().lower()
        if value in {"auto", "none", "null"}:
            embedding.use_safetensors = None
        elif value in {"true", "1", "yes"}:
            embedding.use_safetensors = True
        elif value in {"false", "0", "no"}:
            embedding.use_safetensors = False
        else:
            raise ValueError(f"embedding.use_safetensors must be auto/true/false, got {embedding.use_safetensors!r}")
    if crop.policy not in {"first", "best_after_k", "best_of_track"}:
        raise ValueError(f"crop.policy must be first|best_after_k|best_of_track, got {crop.policy!r}")
    if embedding.head_checkpoint:
        head_path = Path(embedding.head_checkpoint)
        if not head_path.is_absolute():
            embedding.head_checkpoint = str((path.parent / head_path).resolve())
    else:
        embedding.head_checkpoint = None

    tracking.classes = [int(c) for c in tracking.classes]
    tracking.max_age = int(tracking.max_age)
    tracking.min_hits = max(1, int(tracking.min_hits))
    tracking.imgsz = int(tracking.imgsz)

    if tracking.backend not in VALID_TRACKING_BACKENDS:
        raise ValueError(
            f"tracking.backend must be one of {sorted(VALID_TRACKING_BACKENDS)}, got {tracking.backend!r}"
        )

    cameras_raw = raw.get("cameras") or []
    if not cameras_raw:
        raise ValueError(f"No cameras configured in {path}")

    camera_ids: set[str] = set()
    cameras: list[CameraConfig] = []
    for cam_raw in cameras_raw:
        if "id" not in cam_raw or "source" not in cam_raw:
            raise ValueError(f"Camera entry requires 'id' and 'source': {cam_raw}")
        camera_id = str(cam_raw["id"])
        if camera_id in camera_ids:
            raise ValueError(f"Duplicate camera id: {camera_id}")
        camera_ids.add(camera_id)
        cameras.append(
            CameraConfig(
                camera_id=camera_id,
                source=_resolve_source(str(cam_raw["source"]), path.parent),
                location=_tuple_or_none(cam_raw.get("location"), float),
                fps=cam_raw.get("fps"),
                resolution=_tuple_or_none(cam_raw.get("resolution"), int),
                neighbors=[str(n) for n in (cam_raw.get("neighbors") or [])],
                time_offset=float(cam_raw.get("time_offset", 0.0) or 0.0),
            )
        )

    if dashboard.port <= 0:
        raise ValueError("dashboard.port must be positive")
    if dashboard.box_sync not in {"exact", "latest"}:
        raise ValueError(f"dashboard.box_sync must be exact|latest, got {dashboard.box_sync!r}")
    if gim.associate_fps <= 0:
        raise ValueError(f"gim.associate_fps must be positive, got {gim.associate_fps!r}")

    return AppConfig(
        runtime=runtime,
        tracking=tracking,
        dashboard=dashboard,
        cameras=cameras,
        embedding=embedding,
        crop=crop,
        topology=topology,
        gim=gim,
        config_path=path,
    )
