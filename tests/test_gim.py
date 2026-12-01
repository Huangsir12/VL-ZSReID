import numpy as np

from vlzsreid.core.config import GIMConfig, TopologyConfig
from vlzsreid.core.types import CameraConfig
from vlzsreid.identity.gim import GlobalIdentityManager
from vlzsreid.identity.topology import Topology


def _gim() -> GlobalIdentityManager:
    cameras = [
        CameraConfig("cam_01", "synthetic:cam_01", location=(0.0, 0.0)),
        CameraConfig("cam_02", "synthetic:cam_02", location=(10.0, 0.0)),
    ]
    topology = Topology(
        cameras,
        TopologyConfig(
            enabled=True,
            auto_line=True,
            line_distance_m=10.0,
            line_time_min=-40.0,
            line_time_max=40.0,
            line_sigma_s=20.0,
            mu_s=20.0,
            sigma_s=5.0,
            time_slack_s=10.0,
        ),
    )
    config = GIMConfig(
        enabled=True,
        candidate_k=8,
        tau_accept=0.9,
        tau_uncertain=0.5,
        tau_new=0.3,
        margin=0.0,
        identity_ttl_s=100.0,
        allow_concurrent_cameras=True,
    )
    return GlobalIdentityManager(config, topology, dim=4)


def test_cross_camera_same_identity():
    gim = _gim()
    v = np.array([1, 0, 0, 0], dtype=np.float32)
    first = gim.associate("cam_01", 1, 0.0, v)
    assert first.state == "new"
    assert first.global_id == "P0001"

    second = gim.associate("cam_02", 2, 1.0, v)
    assert second.state == "assigned"
    assert second.global_id == "P0001"
    assert second.score_parts["temporal"] == 1.0

    record = gim.get("P0001")
    assert record is not None
    assert set(record.active_tracks) == {"cam_01", "cam_02"}
    assert set(record.cameras_visited) == {"cam_01", "cam_02"}


def test_different_appearance_creates_new_identity():
    gim = _gim()
    a = gim.associate("cam_01", 1, 0.0, np.array([1, 0, 0, 0], dtype=np.float32))
    b = gim.associate("cam_02", 2, 1.0, np.array([0, 1, 0, 0], dtype=np.float32))
    assert a.global_id != b.global_id
    assert b.state == "new"


def test_time_window_rejects_stale_candidate():
    gim = _gim()
    gim.associate("cam_01", 1, 0.0, np.array([1, 0, 0, 0], dtype=np.float32))
    result = gim.associate("cam_02", 2, 1000.0, np.array([1, 0, 0, 0], dtype=np.float32))
    assert result.state == "new"
    assert result.global_id != "P0001"


def test_same_camera_conflict_creates_new_identity():
    gim = _gim()
    first = gim.associate("cam_01", 1, 0.0, np.array([1, 0, 0, 0], dtype=np.float32))
    conflict = gim.associate("cam_01", 2, 1.0, np.array([1, 0, 0, 0], dtype=np.float32))
    assert conflict.global_id != first.global_id
    assert conflict.state == "new"


def test_track_end_lifecycle():
    gim = _gim()
    gim.associate("cam_01", 1, 0.0, np.array([1, 0, 0, 0], dtype=np.float32))
    gim.associate("cam_02", 2, 1.0, np.array([1, 0, 0, 0], dtype=np.float32))
    gim.on_track_end("cam_01", 1)
    record = gim.get("P0001")
    assert record is not None and record.state == "active"
    gim.on_track_end("cam_02", 2)
    assert record.state == "lost"
    snapshot = gim.identities_snapshot()
    assert len(snapshot) == 1
    assert snapshot[0]["state"] == "lost"
