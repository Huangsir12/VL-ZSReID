from __future__ import annotations

from vlzsreid.io.video_source import SyntheticSource
from vlzsreid.tracking.detector import MotionDetector, SyntheticDetector


def test_synthetic_detector_matches_scene_boxes():
    source = SyntheticSource("cam", fps=15.0, n_people=2)
    frame = source.read()
    assert frame is not None
    detector = SyntheticDetector(source.scene)
    detections = detector.detect(frame)
    assert len(detections) == 2
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        assert 0 <= x1 < x2 <= frame.width
        assert 0 <= y1 < y2 <= frame.height


def test_motion_detector_finds_moving_people():
    source = SyntheticSource("cam", fps=15.0, n_people=2)
    detector = MotionDetector(min_area=200.0)
    found = 0
    for _ in range(6):
        frame = source.read()
        assert frame is not None
        detections = detector.detect(frame)
        found = max(found, len(detections))
    assert found >= 1
