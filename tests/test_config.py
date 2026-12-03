from pathlib import Path

import pytest

from vlzsreid.core.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_load_demo_config():
    cfg = load_config(ROOT / "configs" / "demo.yaml")
    assert len(cfg.cameras) == 3
    assert cfg.tracking.backend == "synthetic"
    assert cfg.runtime.target_fps == 15
    assert cfg.cameras[0].camera_id == "cam_01"
    assert cfg.cameras[0].is_synthetic


def test_load_video_config_resolves_relative_paths():
    cfg = load_config(ROOT / "configs" / "demo_videos.yaml")
    assert len(cfg.cameras) == 2
    for camera in cfg.cameras:
        assert Path(camera.source).is_absolute()
        assert camera.source.endswith(".mp4")


def test_load_site6_embedding_offline_options():
    cfg = load_config(ROOT / "configs" / "site6.yaml")
    assert cfg.embedding.use_safetensors is False
    assert cfg.dashboard.snapshot_fps == 3
    assert cfg.gim.enabled is True


def test_duplicate_camera_ids_rejected(tmp_path):
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text(
        """
cameras:
  - id: cam_01
    source: synthetic:cam_01
  - id: cam_01
    source: synthetic:cam_01
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate camera id"):
        load_config(cfg_path)


def test_empty_camera_list_rejected(tmp_path):
    cfg_path = tmp_path / "empty.yaml"
    cfg_path.write_text("cameras: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No cameras configured"):
        load_config(cfg_path)
