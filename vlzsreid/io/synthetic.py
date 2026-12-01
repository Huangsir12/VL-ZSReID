from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import cv2
import numpy as np

PALETTE = [
    (80, 200, 120),   # green
    (66, 135, 245),   # blue
    (245, 130, 66),   # orange
    (220, 90, 160),   # magenta
    (60, 200, 220),   # cyan
    (200, 190, 70),   # yellow
]


@dataclass
class SyntheticPerson:
    person_id: int
    color: tuple[int, int, int]
    period: float
    phase: float
    y_frac: float
    width: float
    height: float
    amplitude: float = 0.36

    def bbox_at(self, t: float, frame_w: int, frame_h: int) -> tuple[float, float, float, float]:
        cx = frame_w * 0.5 + self.amplitude * frame_w * math.sin(
            2.0 * math.pi * t / self.period + self.phase
        )
        cy = frame_h * self.y_frac + 14.0 * math.sin(
            2.0 * math.pi * t / (self.period * 0.62) + self.phase * 1.7
        )
        x1 = cx - self.width * 0.5
        x2 = cx + self.width * 0.5
        y1 = cy - self.height
        y2 = cy + 3.0
        x1 = max(2.0, min(frame_w - 3.0, x1))
        x2 = max(x1 + 8.0, min(frame_w - 2.0, x2))
        y1 = max(2.0, min(frame_h - 3.0, y1))
        y2 = max(y1 + 8.0, min(frame_h - 2.0, y2))
        return (x1, y1, x2, y2)


class SyntheticScene:
    """Deterministic, renderable multi-person scene for local demos/tests."""

    def __init__(self, camera_id: str, width: int = 960, height: int = 540, n_people: int = 3):
        self.camera_id = camera_id
        self.width = width
        self.height = height
        seed = zlib.crc32(camera_id.encode("utf-8"))
        self.rng = np.random.default_rng(seed)
        self.people = self._make_people(n_people)
        self._background = self._make_background()

    def _make_people(self, n_people: int) -> list[SyntheticPerson]:
        n = max(1, min(n_people, len(PALETTE)))
        y_bands = np.linspace(0.48, 0.82, n)
        people: list[SyntheticPerson] = []
        for i in range(n):
            people.append(
                SyntheticPerson(
                    person_id=i + 1,
                    color=PALETTE[(i + self.rng.integers(0, len(PALETTE))) % len(PALETTE)],
                    period=float(self.rng.uniform(5.5, 9.0)),
                    phase=float(self.rng.uniform(0.0, 2.0 * math.pi)),
                    y_frac=float(y_bands[i] + self.rng.uniform(-0.02, 0.02)),
                    width=float(self.rng.uniform(46.0, 68.0)),
                    height=float(self.rng.uniform(105.0, 150.0)),
                    amplitude=float(self.rng.uniform(0.30, 0.40)),
                )
            )
        return people

    def _make_background(self) -> np.ndarray:
        h, w = self.height, self.width
        top = np.array([28, 24, 22], dtype=np.float32)
        bottom = np.array([52, 58, 66], dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        bg = top[None, None, :] * (1.0 - ramp) + bottom[None, None, :] * ramp
        bg = np.repeat(bg, w, axis=1).astype(np.uint8)

        # Floor / perspective lines for a sales-office-like scene.
        horizon = int(h * 0.30)
        cv2.line(bg, (0, horizon), (w, horizon), (70, 76, 84), 2)
        for i in range(-6, 7):
            x_bottom = int(w * 0.5 + i * w * 0.12)
            cv2.line(bg, (int(w * 0.5), horizon), (x_bottom, h), (58, 62, 70), 1)
        for frac in (0.45, 0.60, 0.78):
            y = int(h * frac)
            cv2.line(bg, (0, y), (w, y), (58, 62, 70), 1)

        # Static "display stands" so the scene is not an empty box.
        cv2.rectangle(bg, (int(w * 0.06), int(h * 0.62)), (int(w * 0.20), int(h * 0.80)), (62, 70, 78), -1)
        cv2.rectangle(bg, (int(w * 0.80), int(h * 0.58)), (int(w * 0.94), int(h * 0.78)), (62, 70, 78), -1)
        cv2.putText(bg, "SYNTHETIC SITE VIEW", (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (110, 118, 128), 2, cv2.LINE_AA)
        cv2.putText(bg, "M0 tracking demo", (24, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (92, 100, 110), 1, cv2.LINE_AA)
        return bg

    def boxes_at(self, t: float) -> list[tuple[tuple[float, float, float, float], int, float]]:
        out = []
        for person in self.people:
            bbox = person.bbox_at(t, self.width, self.height)
            out.append((bbox, person.person_id, 0.95))
        return out

    def render(self, t: float) -> np.ndarray:
        frame = self._background.copy()
        for person in self.people:
            x1, y1, x2, y2 = person.bbox_at(t, self.width, self.height)
            cx = int((x1 + x2) * 0.5)
            bw = max(10, int(x2 - x1))
            bh = max(20, int(y2 - y1))

            # Shadow.
            cv2.ellipse(
                frame,
                (cx, int(y2)),
                (max(8, bw // 2), max(3, bh // 14)),
                0,
                0,
                360,
                (34, 38, 44),
                -1,
                cv2.LINE_AA,
            )

            color = person.color
            dark = tuple(int(c * 0.55) for c in color)
            light = tuple(min(255, int(c * 1.25)) for c in color)

            # Legs.
            leg_top = int(y1 + bh * 0.68)
            leg_w = max(4, bw // 6)
            cv2.rectangle(frame, (cx - leg_w * 2, leg_top), (cx - leg_w, int(y2)), dark, -1)
            cv2.rectangle(frame, (cx + leg_w, leg_top), (cx + leg_w * 2, int(y2)), dark, -1)

            # Body.
            body_x1 = int(cx - bw * 0.40)
            body_x2 = int(cx + bw * 0.40)
            body_y1 = int(y1 + bh * 0.22)
            body_y2 = leg_top + 4
            cv2.rectangle(frame, (body_x1, body_y1), (body_x2, body_y2), color, -1)
            cv2.rectangle(frame, (body_x1, body_y1), (body_x2, body_y2), light, 1)
            # Backpack.
            cv2.rectangle(
                frame,
                (body_x2 - 4, body_y1 + int(bh * 0.10)),
                (body_x2 + max(4, bw // 8), body_y2 - int(bh * 0.10)),
                dark,
                -1,
            )

            # Head.
            head_r = max(5, int(bh * 0.095))
            head_cy = int(y1 + head_r + 2)
            cv2.circle(frame, (cx, head_cy), head_r, (175, 190, 205), -1, cv2.LINE_AA)
            cv2.circle(frame, (cx, head_cy), head_r, (210, 220, 230), 1, cv2.LINE_AA)

        # Light sensor noise so the frame looks less synthetic.
        noise = self.rng.normal(0.0, 1.8, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return frame
