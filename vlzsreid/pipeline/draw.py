from __future__ import annotations

import cv2
import numpy as np

from vlzsreid.core.types import Track

# BGR colors, readable on dark and light backgrounds.
TRACK_COLORS = [
    (80, 200, 120),
    (66, 135, 245),
    (245, 130, 66),
    (220, 90, 160),
    (60, 200, 220),
    (200, 190, 70),
    (150, 120, 245),
    (90, 220, 160),
]


def _color_for(track_id: int) -> tuple[int, int, int]:
    return TRACK_COLORS[int(track_id) % len(TRACK_COLORS)]


def draw_tracks(
    frame: np.ndarray,
    camera_id: str,
    tracks: list[Track],
    *,
    fps: float | None = None,
    backend: str = "",
    title: str = "VL-ZSReID",
    mode_label: str = "VL-ZSReID",
    show_lost: bool = False,
) -> np.ndarray:
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    drawable = tracks if show_lost else [t for t in tracks if t.state == "active"]

    for track in drawable:
        x1, y1, x2, y2 = (int(round(v)) for v in track.bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        color = _color_for(track.track_id)
        if track.global_id:
            label = f"{track.global_id} | t{track.track_id}"
        else:
            label = f"t{track.track_id}"
        if track.identity_state == "confirming":
            label += "?"
        label += f" {track.score:.2f}"

        if track.state == "lost":
            color = (140, 140, 140)
            thickness = 1
        else:
            thickness = 2
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(th + 6, y1 - 4)
        cv2.rectangle(
            canvas,
            (x1, label_y - th - 5),
            (x1 + tw + 8, label_y + baseline - 1),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (x1 + 4, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (12, 14, 18),
            1,
            cv2.LINE_AA,
        )

    # Header bar.
    header = f"{camera_id}"
    if backend:
        header += f"  |  {backend}"
    if fps is not None:
        header += f"  |  {fps:.1f} fps"
    header += f"  |  {len([t for t in tracks if t.state == 'active'])} tracks"
    cv2.rectangle(canvas, (0, 0), (w, 30), (16, 18, 22), -1)
    cv2.putText(canvas, header, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (225, 230, 238), 1, cv2.LINE_AA)
    (mw, _mh), _ = cv2.getTextSize(mode_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(
        canvas,
        mode_label,
        (w - mw - 12, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (120, 140, 160),
        1,
        cv2.LINE_AA,
    )
    return canvas


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def encode_raw_jpeg(frame: np.ndarray, max_width: int = 960, quality: int = 80) -> bytes:
    """Downscale a raw camera frame for the client-side overlay stream."""
    h, w = frame.shape[:2]
    if max_width > 0 and w > max_width:
        scale = float(max_width) / float(w)
        frame = cv2.resize(frame, (int(max_width), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    return encode_jpeg(frame, quality=quality)
