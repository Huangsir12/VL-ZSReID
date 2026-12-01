from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from vlzsreid.io.synthetic import SyntheticScene


def write_video(path: Path, scene: SyntheticScene, duration_s: float, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (scene.width, scene.height))
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV cannot open VideoWriter for {path} (mp4v)")
    frames = max(1, int(round(duration_s * fps)))
    for i in range(frames):
        writer.write(scene.render(i / fps))
    writer.release()


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic multi-camera demo videos")
    parser.add_argument("--out-dir", default="data/demo")
    parser.add_argument("--duration", type=float, default=15.0)
    parser.add_argument("--fps", type=float, default=15.0)
    parser.add_argument("--cameras", nargs="+", default=["cam01", "cam02"])
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    for camera in args.cameras:
        scene = SyntheticScene(camera, n_people=3)
        path = out_dir / f"{camera}.mp4"
        write_video(path, scene, args.duration, args.fps)
        print(f"wrote {path} ({scene.width}x{scene.height}, {args.duration:.0f}s @ {args.fps:.0f} fps)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
