from __future__ import annotations

import logging
import time
from typing import Protocol

import cv2

from vlzsreid.core.config import RuntimeConfig
from vlzsreid.core.types import CameraConfig, Frame
from vlzsreid.io.synthetic import SyntheticScene

logger = logging.getLogger(__name__)

LIVE_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://")


class FrameSource(Protocol):
    camera_id: str
    fps: float
    source_desc: str
    is_synthetic: bool

    def read(self) -> Frame | None: ...
    def release(self) -> None: ...
    def frame_step(self, target_fps: float) -> int: ...


class VideoSource:
    def __init__(
        self,
        camera_id: str,
        source: str,
        fps: float | None = None,
        loop: bool = False,
        decode_threads: int = 1,
    ):
        self.camera_id = camera_id
        self.source = source
        self.loop = loop
        self.is_live = source.startswith(LIVE_PREFIXES)
        self.is_synthetic = False
        self.source_desc = source
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            self._cap.release()
            raise OSError(f"Unable to open video source for {camera_id}: {source}")
        if decode_threads and int(decode_threads) > 0:
            self._cap.set(cv2.CAP_PROP_N_THREADS, int(decode_threads))

        src_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (1.0 <= src_fps <= 240.0):
            src_fps = 25.0
        self.fps = float(fps or src_fps)
        self.width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.frame_id = 0
        self._start_time = time.time()
        self._loop_count = 0

    def read(self) -> Frame | None:
        ok, image = self._cap.read()
        if not ok and self.loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, image = self._cap.read()
            if ok:
                self._loop_count += 1
        if not ok or image is None:
            return None
        self.frame_id += 1
        timestamp = time.time() - self._start_time if self.is_live else self.frame_id / self.fps
        return Frame(
            camera_id=self.camera_id,
            frame_id=self.frame_id,
            timestamp=timestamp,
            image=image,
        )

    def release(self) -> None:
        self._cap.release()

    def frame_step(self, target_fps: float) -> int:
        if self.is_live or target_fps <= 0:
            return 1
        return max(1, int(round(self.fps / target_fps)))


class SyntheticSource:
    def __init__(
        self,
        camera_id: str,
        fps: float | None = None,
        width: int = 960,
        height: int = 540,
        n_people: int = 3,
    ):
        self.camera_id = camera_id
        self.fps = float(fps or 15.0)
        self.source_desc = f"synthetic:{camera_id}"
        self.is_synthetic = True
        self.scene = SyntheticScene(camera_id, width=width, height=height, n_people=n_people)
        self.width = width
        self.height = height
        self.frame_id = 0

    def read(self) -> Frame | None:
        timestamp = self.frame_id / self.fps
        image = self.scene.render(timestamp)
        self.frame_id += 1
        return Frame(
            camera_id=self.camera_id,
            frame_id=self.frame_id,
            timestamp=timestamp,
            image=image,
        )

    def release(self) -> None:
        return None

    def frame_step(self, target_fps: float) -> int:
        return 1


def open_source(
    camera: CameraConfig,
    runtime: RuntimeConfig,
    *,
    force_synthetic: bool = False,
) -> FrameSource:
    if force_synthetic or camera.is_synthetic:
        return SyntheticSource(
            camera.camera_id,
            fps=camera.fps or runtime.target_fps,
            width=960,
            height=540,
        )

    try:
        return VideoSource(
            camera.camera_id,
            source=camera.source,
            fps=camera.fps,
            loop=runtime.loop,
            decode_threads=runtime.decode_threads,
        )
    except OSError:
        if not runtime.synthetic_fallback:
            raise
        logger.warning(
            "Video source for %s is unavailable (%s); falling back to synthetic scene.",
            camera.camera_id,
            camera.source,
        )
        return SyntheticSource(camera.camera_id, fps=camera.fps or runtime.target_fps)
