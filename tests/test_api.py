from __future__ import annotations

import time

from fastapi.testclient import TestClient

from vlzsreid.api.server import create_app
from vlzsreid.core.config import AppConfig, DashboardConfig, RuntimeConfig, TrackingConfig
from vlzsreid.core.types import CameraConfig
from vlzsreid.pipeline.orchestrator import Orchestrator


def _config() -> AppConfig:
    return AppConfig(
        runtime=RuntimeConfig(device="cpu", target_fps=20.0, loop=True),
        tracking=TrackingConfig(backend="synthetic", max_age=10, iou=0.25),
        dashboard=DashboardConfig(host="127.0.0.1", port=6006, tile_fps=10.0),
        cameras=[
            CameraConfig(camera_id="cam_a", source="synthetic:cam_a"),
            CameraConfig(camera_id="cam_b", source="synthetic:cam_b"),
        ],
    )


def _wait_for_frames(orchestrator: Orchestrator, timeout: float = 4.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if orchestrator.get_jpeg("cam_a") is not None and orchestrator.get_jpeg("cam_b") is not None:
            return
        time.sleep(0.05)
    raise AssertionError("workers did not produce frames in time")


def _wait_for_identities(orchestrator: Orchestrator, timeout: float = 4.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if any(t.get("global_id") for t in orchestrator.tracks_snapshot()):
            return
        time.sleep(0.05)
    raise AssertionError("no global IDs assigned in time")


def test_http_endpoints_and_snapshot():
    cfg = _config()
    orchestrator = Orchestrator(cfg)
    orchestrator.start()
    try:
        _wait_for_frames(orchestrator)
        _wait_for_identities(orchestrator)
        app = create_app(orchestrator, cfg)
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"
            assert health.json()["started"] is True

            cameras = client.get("/api/cameras").json()["cameras"]
            assert {c["camera_id"] for c in cameras} == {"cam_a", "cam_b"}
            assert all(c["backend"] == "synthetic_iou" for c in cameras)
            assert all(c["frames"] > 0 for c in cameras)

            tracks = client.get("/api/tracks").json()["tracks"]
            assert isinstance(tracks, list)
            assert any(t.get("global_id") for t in tracks)

            identities = client.get("/api/identities").json()
            assert identities["identities"]
            assert identities["stats"]["identities"] >= 1

            metrics = client.get("/api/metrics").json()
            assert metrics["cameras"] == 2
            assert metrics["frames"] > 0
            assert metrics["identities"] >= 1

            events = client.get("/api/events").json()["events"]
            assert isinstance(events, list)

            snapshot = client.get("/snapshot/cam_a.jpg")
            assert snapshot.status_code == 200
            assert snapshot.headers["content-type"].startswith("image/jpeg")
            assert len(snapshot.content) > 500

            unknown_raw = client.get("/rawvideo/nope.mjpg")
            assert unknown_raw.status_code == 404
    finally:
        orchestrator.stop()


def test_raw_display_frame_and_overlay():
    cfg = _config()
    orchestrator = Orchestrator(cfg)
    orchestrator.start()
    try:
        _wait_for_frames(orchestrator)
        deadline = time.time() + 3.0
        jpeg = None
        while time.time() < deadline:
            jpeg, frame_id = orchestrator.get_raw_jpeg("cam_a")
            if jpeg is not None:
                break
            time.sleep(0.05)
        assert jpeg is not None and len(jpeg) > 500
        assert frame_id > 0

        tracks = orchestrator.tracks_overlay()
        assert tracks
        normalized = [t for t in tracks if "bbox_norm" in t]
        assert normalized
        for track in normalized:
            assert len(track["bbox_norm"]) == 4
            assert all(0.0 <= value <= 1.0 for value in track["bbox_norm"])
    finally:
        orchestrator.stop()


def test_websocket_snapshot_and_tracks():
    cfg = _config()
    orchestrator = Orchestrator(cfg)
    orchestrator.start()
    try:
        _wait_for_frames(orchestrator)
        app = create_app(orchestrator, cfg)
        with TestClient(app) as client:
            with client.websocket_connect("/ws/events") as ws:
                seen = set()
                for _ in range(8):
                    data = ws.receive_json()
                    seen.add(data.get("type"))
                    if data.get("type") == "snapshot":
                        assert len(data["cameras"]) == 2
                        assert "metrics" in data
                    if data.get("type") == "tracks":
                        assert any("bbox_norm" in t for t in data["tracks"])
                    if {"snapshot", "tracks"} <= seen:
                        break
                assert {"snapshot", "tracks"} <= seen
    finally:
        orchestrator.stop()
