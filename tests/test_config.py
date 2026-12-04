from pathlib import Path

import pytest

from vlzsreid.core.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def test_load_site6_base_config():
    cfg = load_config(ROOT / "configs" / "site6.yaml")
    assert cfg.tracking.detector == "yolo11n.pt"
    assert cfg.embedding.head_checkpoint is None
    assert cfg.embedding.allow_mock is True
    assert cfg.embedding.use_safetensors is False
    assert cfg.dashboard.snapshot_fps == 3
    assert cfg.dashboard.port == 6006
    assert cfg.dashboard.display_fps == 25
    assert cfg.runtime.target_fps == 25
    assert cfg.tracking.batch is True
    assert cfg.tracking.imgsz == 640
    assert cfg.gim.enabled is True
    assert cfg.gim.tau_accept == pytest.approx(0.78)


def test_load_site6_trained_config():
    cfg = load_config(ROOT / "configs" / "site6_trained.yaml")
    assert "site_det" in cfg.tracking.detector
    assert cfg.embedding.backend == "clip"
    assert cfg.embedding.allow_mock is False
    assert cfg.embedding.head_checkpoint is not None
    assert Path(cfg.embedding.head_checkpoint).name == "best.pt"
    assert "reid_head" in cfg.embedding.head_checkpoint
    assert cfg.dashboard.port == 6007
    assert cfg.gim.tau_accept == pytest.approx(0.90)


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
