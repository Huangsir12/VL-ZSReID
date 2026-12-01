from vlzsreid.core.config import CropConfig
from vlzsreid.io.video_source import SyntheticSource
from vlzsreid.tracking.crop_selector import CropSelector


def test_best_after_k_emits_once():
    source = SyntheticSource("cam", fps=15.0, n_people=1)
    selector = CropSelector(CropConfig(policy="best_after_k", k=3, margin=0.08, min_size=16))
    emitted = []
    for _ in range(5):
        frame = source.read()
        assert frame is not None
        bbox, _pid, score = source.scene.boxes_at(frame.timestamp)[0]
        candidate = selector.add("cam", 1, frame, bbox, score)
        if candidate is not None:
            emitted.append(candidate)
    assert len(emitted) == 1
    assert emitted[0].crop.size > 0
    assert emitted[0].quality > 0

    selector.remove("cam", 1)
    frame = source.read()
    bbox, _pid, score = source.scene.boxes_at(frame.timestamp)[0]
    assert selector.add("cam", 1, frame, bbox, score) is None  # needs k again


def test_first_policy_emits_immediately():
    source = SyntheticSource("cam", fps=15.0, n_people=1)
    selector = CropSelector(CropConfig(policy="first", k=3, margin=0.05, min_size=16))
    frame = source.read()
    bbox, _pid, score = source.scene.boxes_at(frame.timestamp)[0]
    candidate = selector.add("cam", 1, frame, bbox, score)
    assert candidate is not None
    assert selector.add("cam", 1, frame, bbox, score) is None
