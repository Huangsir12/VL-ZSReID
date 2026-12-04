from __future__ import annotations

import cv2
import numpy as np

from vlzsreid.core.types import Frame
from vlzsreid.pipeline.orchestrator import RuntimeState


def _solid_frame(color, frame_id: int) -> Frame:
    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[:, :] = color
    return Frame(camera_id="cam", frame_id=frame_id, timestamp=frame_id / 25.0, image=image)


def _mean_bgr(jpeg: bytes):
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    return image.reshape(-1, 3).mean(axis=0)


def test_exact_display_uses_detection_frame_and_latest_uses_newest_raw():
    state = RuntimeState()
    detection_frame = _solid_frame((0, 0, 255), frame_id=10)  # red BGR
    newest_raw = _solid_frame((255, 0, 0), frame_id=11)  # blue BGR

    state.update(
        "cam",
        [],
        fps=25.0,
        frames=detection_frame.frame_id,
        total_tracks=0,
        width=detection_frame.width,
        height=detection_frame.height,
        last_ts=detection_frame.timestamp,
        image=detection_frame.image,
    )
    state.update_raw("cam", newest_raw)

    exact, exact_id = state.get_display_jpeg("cam", max_width=0, quality=95, exact=True)
    latest, latest_id = state.get_display_jpeg("cam", max_width=0, quality=95, exact=False)

    assert exact is not None and exact_id == 10
    assert latest is not None and latest_id == 11
    assert _mean_bgr(exact)[2] > 200  # red channel high
    assert _mean_bgr(latest)[0] > 200  # blue channel high
