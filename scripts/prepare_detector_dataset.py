from __future__ import annotations

import argparse
import collections
from pathlib import Path

import yaml


def validate_label(path: Path) -> tuple[int, int]:
    boxes = 0
    invalid = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        boxes += 1
        if len(parts) != 5:
            invalid += 1
            continue
        try:
            cls = int(float(parts[0]))
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            invalid += 1
            continue
        if cls != 0 or any(v < 0.0 or v > 1.0 for v in coords):
            invalid += 1
    return boxes, invalid


def split_segment(start: int, end: int, gap: int) -> dict[str, range]:
    n = end - start
    train_end = start + int(n * 0.70)
    val_start = train_end + gap
    val_end = start + int(n * 0.85)
    test_start = val_end + gap
    return {
        "train": range(start, max(start, train_end - gap)),
        "val": range(min(end, val_start), max(min(end, val_start), val_end - gap)),
        "test": range(min(end, test_start), end),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare YOLO detector dataset lists from DaJiXiang labels")
    parser.add_argument("--detect-dir", default="data/label/Dajixiang_detect")
    parser.add_argument(
        "--segments",
        nargs="+",
        default=["0:896", "896:1711"],
        help="Index segments from different cameras/sessions, e.g. 0:896 896:1711",
    )
    parser.add_argument("--gap", type=int, default=10, help="Frames/images gap between splits")
    parser.add_argument("--out-yaml", default="data/label/Dajixiang_detect/dataset.yaml")
    parser.add_argument("--out-report", default="docs/DETECTOR_DATASET.md")
    args = parser.parse_args()

    detect_dir = Path(args.detect_dir).resolve()
    images_dir = detect_dir / "images"
    labels_dir = detect_dir / "labels"
    images = sorted(images_dir.glob("*.jpg"))
    if not images:
        raise SystemExit(f"No images under {images_dir}")

    segments = []
    for spec in args.segments:
        start, end = (int(v) for v in spec.split(":"))
        segments.append((max(0, start), min(len(images), end)))

    splits = {"train": [], "val": [], "test": []}
    for start, end in segments:
        ranges = split_segment(start, end, args.gap)
        for split, indices in ranges.items():
            splits[split].extend(images[i] for i in indices if 0 <= i < len(images))

    boxes_total = 0
    invalid_total = 0
    boxes_per_image = []
    for image in images:
        label = labels_dir / f"{image.stem}.txt"
        if not label.exists():
            continue
        boxes, invalid = validate_label(label)
        boxes_total += boxes
        invalid_total += invalid
        boxes_per_image.append(boxes)

    splits_dir = detect_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split, paths in splits.items():
        out = splits_dir / f"{split}.txt"
        out.write_text("\n".join(str(p) for p in paths) + "\n", encoding="utf-8")

    dataset_yaml = {
        "path": str(detect_dir),
        "train": "splits/train.txt",
        "val": "splits/val.txt",
        "test": "splits/test.txt",
        "names": {0: "person"},
    }
    out_yaml = Path(args.out_yaml)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    report = [
        "# 检测训练数据准备",
        "",
        f"- 数据目录：`{detect_dir}`",
        f"- 图像/标签：{len(images)} / {len(list(labels_dir.glob('*.txt')))}",
        f"- 总框数：{boxes_total}；非法标签：{invalid_total}",
        f"- 每图平均框数：{boxes_total / max(1, len(boxes_per_image)):.2f}",
        f"- 分段：{args.segments}；split 间隔：{args.gap} 张",
        f"- train/val/test：{len(splits['train'])} / {len(splits['val'])} / {len(splits['test'])}",
        "",
        f"生成：`{out_yaml}` 和 `{splits_dir}/*.txt`。",
        "",
        "用法：",
        "",
        "```bash",
        f"yolo detect train model=yolo11n.pt data={out_yaml} imgsz=640 epochs=50 batch=16",
        "```",
        "",
        "注意：",
        "",
        "1. 数据由 1fps 抽帧得到、只覆盖相邻两路视频；不要随机按帧切分，本脚本按分段+时间切分。",
        "2. 若要覆盖全部 6 路，需要补充另外 4 路的检测标注。",
        "3. 训练后仍需在 6 路视频上验证跨镜关联，而不是只看检测 mAP。",
        "",
    ]
    out_report = Path(args.out_report)
    out_report.parent.mkdir(parents=True, exist_ok=True)
    out_report.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
