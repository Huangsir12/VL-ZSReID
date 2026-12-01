from __future__ import annotations

from vlzsreid.core.types import Detection, TrackObservation, bbox_iou
from vlzsreid.io.video_source import SyntheticSource
from vlzsreid.tracking.service import TrackingService
from vlzsreid.tracking.tracker import IoUTracker, SyntheticBackend


def _service(max_age: int = 5) -> tuple[TrackingService, SyntheticSource]:
    source = SyntheticSource("test_cam", fps=15.0, n_people=2)
    backend = SyntheticBackend(source.scene, iou_threshold=0.25, max_age=max_age)
    return TrackingService("test_cam", backend, max_age=max_age), source


def test_synthetic_tracking_keeps_stable_ids():
    service, source = _service()
    ids_by_frame: list[set[int]] = []
    started = 0
    for _ in range(75):
        frame = source.read()
        assert frame is not None
        tracks, events = service.process(frame)
        started += sum(1 for e in events if e["type"] == "track_started")
        ids_by_frame.append({t.track_id for t in tracks if t.state == "active"})

    assert started >= 2
    # At least one track should persist across most of the sequence.
    all_ids = set().union(*ids_by_frame)
    assert len(all_ids) >= 2
    longest = max(sum(1 for frame_ids in ids_by_frame if tid in frame_ids) for tid in all_ids)
    assert longest >= 50


def test_lost_and_ended_lifecycle():
    class ControllableBackend:
        name = "test"

        def __init__(self):
            self.observations = []

        def process(self, frame):
            return list(self.observations)

        def reset(self):
            self.observations.clear()

    backend = ControllableBackend()
    service = TrackingService("cam", backend, max_age=3)
    source = SyntheticSource("cam", fps=15.0, n_people=1)

    backend.observations = [TrackObservation(track_id=1, bbox=(10, 10, 60, 120))]
    tracks, events = service.process(source.read())
    assert tracks and any(e["type"] == "track_started" for e in events)

    backend.observations = []
    seen_lost = False
    seen_ended = False
    for _ in range(6):
        _, events = service.process(source.read())
        seen_lost = seen_lost or any(e["type"] == "track_lost" for e in events)
        seen_ended = seen_ended or any(e["type"] == "track_ended" for e in events)
        if seen_ended:
            break

    assert seen_lost
    assert seen_ended
    assert not service.tracks


def test_iou_tracker_matches_moving_detections():
    tracker = IoUTracker(iou_threshold=0.2, max_age=5)
    obs1 = tracker.update([Detection((10, 10, 60, 120)), Detection((300, 50, 350, 160))], 0.0)
    assert len(obs1) == 2
    id_a, id_b = sorted(o.track_id for o in obs1)

    obs2 = tracker.update([Detection((14, 10, 64, 120)), Detection((296, 50, 346, 160))], 0.1)
    assert sorted(o.track_id for o in obs2) == [id_a, id_b]


def test_bbox_iou_bounds():
    assert bbox_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert bbox_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert 0.0 < bbox_iou((0, 0, 10, 10), (5, 5, 15, 15)) < 1.0
