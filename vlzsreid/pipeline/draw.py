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


def _draw_box(
    canvas: np.ndarray,
    *,
    bbox,
    track_id: int,
    score: float,
    state: str,
    global_id: str | None,
    identity_state: str,
    scale: float = 1.0,
) -> None:
    h, w = canvas.shape[:2]
    x1, y1, x2, y2 = (float(v) * scale for v in bbox)
    x1, y1 = max(0, int(round(x1))), max(0, int(round(y1)))
    x2, y2 = min(w - 1, int(round(x2))), min(h - 1, int(round(y2)))
    if x2 <= x1 or y2 <= y1:
        return

    lost = state == "lost"
    color = (140, 140, 140) if lost else _color_for(track_id)
    thickness = 1 if lost else 2

    label = f"{global_id} | t{track_id}" if global_id else f"t{track_id}"
    if identity_state == "confirming":
        label += "?"
    label += f" {float(score):.2f}"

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


def _draw_header(
    canvas: np.ndarray,
    camera_id: str,
    tracks,
    *,
    fps: float | None,
    backend: str,
    mode_label: str,
) -> None:
    h, w = canvas.shape[:2]
    active = len([t for t in tracks if (t.state if hasattr(t, "state") else t.get("state")) == "active"])
    header = f"{camera_id}"
    if backend:
        header += f"  |  {backend}"
    if fps is not None:
        header += f"  |  {fps:.1f} fps"
    header += f"  |  {active} tracks"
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
    scale: float = 1.0,
    header: bool = True,
) -> np.ndarray:
    canvas = frame.copy()
    drawable = tracks if show_lost else [t for t in tracks if t.state == "active"]

    for track in drawable:
        _draw_box(
            canvas,
            bbox=track.bbox,
            track_id=track.track_id,
            score=track.score,
            state=track.state,
            global_id=track.global_id,
            identity_state=track.identity_state,
            scale=scale,
        )

    if header:
        _draw_header(canvas, camera_id, tracks, fps=fps, backend=backend, mode_label=mode_label)
    return canvas


def draw_track_dicts(
    frame: np.ndarray,
    camera_id: str,
    tracks: list[dict],
    *,
    scale: float = 1.0,
    show_lost: bool = False,
    header: bool = False,
    fps: float | None = None,
    backend: str = "",
    mode_label: str = "VL-ZSReID",
) -> np.ndarray:
    """Draw serialized tracks (RuntimeState snapshots) onto a frame."""
    canvas = frame.copy()
    for track in tracks:
        state = str(track.get("state") or "active")
        if not show_lost and state != "active":
            continue
        bbox = track.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        _draw_box(
            canvas,
            bbox=bbox,
            track_id=int(track.get("track_id") or 0),
            score=float(track.get("score") or 0.0),
            state=state,
            global_id=track.get("global_id"),
            identity_state=str(track.get("identity_state") or "new"),
            scale=scale,
        )
    if header:
        _draw_header(canvas, camera_id, tracks, fps=fps, backend=backend, mode_label=mode_label)
    return canvas


def resize_frame(frame: np.ndarray, max_width: int = 960) -> tuple[np.ndarray, float]:
    """Downscale preserving aspect ratio; return (image, applied scale)."""
    h, w = frame.shape[:2]
    if max_width > 0 and w > max_width:
        scale = float(max_width) / float(w)
        resized = cv2.resize(
            frame,
            (int(max_width), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        return resized, scale
    return frame, 1.0


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()
