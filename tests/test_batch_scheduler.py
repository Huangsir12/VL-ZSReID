from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from vlzsreid.core.types import Detection
from vlzsreid.tracking.batch import BatchDetectionScheduler, _TrackerDetections, make_bytetrack


def test_scheduler_batches_concurrent_camera_submissions():
    batch_sizes: list[int] = []

    def fake_predict(images):
        batch_sizes.append(len(images))
        return [[Detection((0.0, 0.0, 10.0, 20.0), 0.9)] for _ in images]

    scheduler = BatchDetectionScheduler(
        fake_predict,
        target_fps=50.0,
        expected_cameras=3,
        gather_s=0.05,
    )
    scheduler.start()
    start = threading.Barrier(3)
    results: dict[str, list[Detection]] = {}

    def submit(camera_id: str):
        start.wait(timeout=2.0)
        results[camera_id] = scheduler.submit(
            camera_id,
            np.zeros((16, 16, 3), dtype=np.uint8),
            0.0,
        )

    threads = [threading.Thread(target=submit, args=(f"cam_{i}",)) for i in range(3)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5.0)
        assert not any(thread.is_alive() for thread in threads)
        assert set(results) == {"cam_0", "cam_1", "cam_2"}
        assert all(len(items) == 1 for items in results.values())
        assert batch_sizes and max(batch_sizes) == 3
    finally:
        scheduler.stop()


def test_scheduler_stop_releases_waiting_camera():
    def empty_predict(images):
        return [[] for _ in images]

    scheduler = BatchDetectionScheduler(
        empty_predict,
        target_fps=1.0,
        expected_cameras=1,
        gather_s=0.0,
    )
    scheduler.start()
    # Serve one request, putting the scheduler into its one-second sleep.
    assert scheduler.submit("warm", np.zeros((8, 8, 3), dtype=np.uint8), 0.0) == []
    error: list[str] = []

    def submit():
        try:
            scheduler.submit("cam", np.zeros((8, 8, 3), dtype=np.uint8), 0.0)
        except RuntimeError as exc:
            error.append(str(exc))

    thread = threading.Thread(target=submit)
    thread.start()
    time.sleep(0.05)
    scheduler.stop()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert error and "stopped" in error[0].lower()


def test_tracker_detections_support_boolean_mask():
    dets = _TrackerDetections(
        np.asarray([[5, 5, 2, 4], [20, 20, 4, 8]], dtype=np.float32),
        np.asarray([0.9, 0.2], dtype=np.float32),
        np.asarray([0, 0], dtype=np.float32),
    )
    subset = dets[np.asarray([True, False])]
    assert len(subset) == 1
    assert subset.xywh.shape == (1, 4)
    assert subset.conf[0] == pytest.approx(0.9)


def test_bytetrack_keeps_id_across_frames():
    pytest.importorskip("ultralytics")
    tracker = make_bytetrack("bytetrack.yaml", frame_rate=25.0)
    ids: set[int] = set()
    for frame in range(8):
        x = 10.0 + frame * 2.0
        dets = _TrackerDetections(
            np.asarray([[x + 20.0, 60.0, 40.0, 80.0]], dtype=np.float32),
            np.asarray([0.9], dtype=np.float32),
            np.asarray([0.0], dtype=np.float32),
        )
        rows = tracker.update(dets, None)
        for row in np.asarray(rows):
            if len(row) >= 8:
                ids.add(int(row[4]))
    assert len(ids) == 1

    empty = _TrackerDetections(
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
    )
    tracker.update(empty, None)  # must age tracks without crashing
