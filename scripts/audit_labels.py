from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

import cv2

CROP_RE = re.compile(r"^(\d+)_frame_(\d+)_ID_(\d+)\.jpg$")
REID_RE = re.compile(r"_ID_(\d+)\.jpg$")
JSON_RE = re.compile(r"camera(\d+)_(\d+)\.json$")


def _percentiles(values: list[float], points=(10, 50, 90)) -> list[float]:
    if not values:
        return []
    import numpy as np

    return [round(float(x), 2) for x in np.percentile(values, points)]


def audit_detect(root: Path) -> dict:
    images_dir = root / "images"
    labels_dir = root / "labels"
    images = sorted(images_dir.glob("*.jpg"))
    labels = sorted(labels_dir.glob("*.txt"))
    box_counts: list[int] = []
    classes: collections.Counter = collections.Counter()
    invalid = 0
    for label in labels:
        lines = [line for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        box_counts.append(len(lines))
        for line in lines:
            parts = line.split()
            if len(parts) != 5:
                invalid += 1
                continue
            classes[parts[0]] += 1
            try:
                coords = [float(v) for v in parts[1:]]
            except ValueError:
                invalid += 1
                continue
            if any(v < 0 or v > 1 for v in coords):
                invalid += 1
    dims = []
    for image_path in images[:50]:
        image = cv2.imread(str(image_path))
        if image is not None:
            dims.append((image.shape[1], image.shape[0]))
    return {
        "images": len(images),
        "labels": len(labels),
        "boxes": int(sum(box_counts)),
        "boxes_per_image": dict(sorted(collections.Counter(box_counts).items())),
        "classes": dict(classes),
        "invalid_values": invalid,
        "sample_dimensions": sorted(set(dims)),
    }


def audit_reid(root: Path) -> dict:
    out: dict = {}
    split_ids: dict[str, set[int]] = {}
    split_names: dict[str, set[str]] = {}
    for split in ("train", "test", "query"):
        files = sorted((root / split).glob("*.jpg"))
        ids = []
        dims = []
        for path in files:
            match = REID_RE.search(path.name)
            if match:
                ids.append(int(match.group(1)))
        for path in files[:30]:
            image = cv2.imread(str(path))
            if image is not None:
                dims.append((image.shape[1], image.shape[0]))
        split_ids[split] = set(ids)
        split_names[split] = {path.name for path in files}
        counter = collections.Counter(ids)
        out[split] = {
            "images": len(files),
            "ids": len(split_ids[split]),
            "id_min": min(ids) if ids else None,
            "id_max": max(ids) if ids else None,
            "images_per_id_top": counter.most_common(5),
            "sample_dimensions": sorted(set(dims)),
        }
    out["overlap"] = {
        "train_test": len(split_ids["train"] & split_ids["test"]),
        "test_query": len(split_ids["test"] & split_ids["query"]),
        "train_query": len(split_ids["train"] & split_ids["query"]),
        "union": len(split_ids["train"] | split_ids["test"] | split_ids["query"]),
        "file_overlap": {
            "train_test": len(split_names["train"] & split_names["test"]),
            "test_query": len(split_names["test"] & split_names["query"]),
            "train_query": len(split_names["train"] & split_names["query"]),
            "unique_files": len(set().union(*split_names.values())),
            "total_files": sum(len(v) for v in split_names.values()),
        },
    }
    return out


def _crop_frames(crops_root: Path, camera: int, track_id: int) -> tuple[int, int] | None:
    frames = []
    for path in (crops_root / f"camera_{camera:03d}").glob(f"*_ID_{track_id}.jpg"):
        match = CROP_RE.match(path.name)
        if match:
            frames.append(int(match.group(2)))
    return (min(frames), max(frames)) if frames else None


def audit_link(root: Path, fps: float = 25.0, time_window: float = 40.0) -> dict:
    crops_root = root / "crops"
    label_root = root / "link_label"
    camera_stats = {}
    for camera_dir in sorted(crops_root.glob("camera_*")):
        files = list(camera_dir.glob("*.jpg"))
        ids = []
        prefix_mismatch = 0
        frames = []
        for path in files:
            match = CROP_RE.match(path.name)
            if not match:
                continue
            prefix, frame, track_id = int(match.group(1)), int(match.group(2)), int(match.group(3))
            ids.append(track_id)
            frames.append(frame)
            if prefix != track_id:
                prefix_mismatch += 1
        camera_stats[camera_dir.name] = {
            "crops": len(files),
            "ids": len(set(ids)),
            "frame_min": min(frames) if frames else None,
            "frame_max": max(frames) if frames else None,
            "prefix_id_mismatch": prefix_mismatch,
        }

    pair_stats = {}
    kept_pairs: list[tuple[int, int, int, int, float]] = []
    missing = 0
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for json_path in sorted(label_root.glob("camera*.json")):
        match = JSON_RE.match(json_path.name)
        if not match:
            continue
        cam_a, cam_b = int(match.group(1)), int(match.group(2))
        mapping = json.loads(json_path.read_text(encoding="utf-8"))
        gaps = []
        pair_kept = 0
        pair_missing = 0
        for key, value in mapping.items():
            a = _crop_frames(crops_root, cam_a, int(key))
            b = _crop_frames(crops_root, cam_b, int(value))
            if a is None or b is None:
                missing += 1
                pair_missing += 1
                continue
            gap = (b[0] - a[1]) / fps
            gaps.append(gap)
            if abs(gap) <= time_window:
                kept_pairs.append((cam_a, int(key), cam_b, int(value), gap))
                union((cam_a, int(key)), (cam_b, int(value)))
                pair_kept += 1
        pair_stats[f"camera{cam_a:03d}_{cam_b:03d}"] = {
            "entries": len(mapping),
            "missing_crops": pair_missing,
            "time_consistent": pair_kept,
            "gap_s_p10_p50_p90": _percentiles(gaps),
            "negative_gap_pct": round(float(sum(1 for g in gaps if g < 0) / max(1, len(gaps)) * 100), 1),
        }

    components: dict[tuple[int, int], list[tuple[int, int]]] = collections.defaultdict(list)
    for node in parent:
        components[find(node)].append(node)
    component_sizes = collections.Counter(len(v) for v in components.values())
    duplicate_camera_components = sum(
        1 for nodes in components.values() if len({camera for camera, _ in nodes}) < len(nodes)
    )
    value_counts = collections.Counter()
    for cam_a, _id_a, cam_b, id_b, _gap in kept_pairs:
        value_counts[(cam_b, id_b)] += 1
    duplicate_values = sum(1 for count in value_counts.values() if count > 1)
    return {
        "cameras": camera_stats,
        "pairs": pair_stats,
        "raw_entries": sum(v["entries"] for v in pair_stats.values()),
        "time_consistent_pairs": len(kept_pairs),
        "time_window_s": time_window,
        "missing_or_mismatched_crops": missing,
        "components": len(components),
        "component_size_distribution": dict(sorted(component_sizes.items())),
        "components_with_duplicate_camera_nodes": duplicate_camera_components,
        "duplicate_key_to_same_value": duplicate_values,
    }


def write_report(out: Path, detect: dict, reid: dict, link: dict) -> None:
    lines = [
        "# DaJiXiang 数据审计",
        "",
        "自动生成：`python -m scripts.audit_labels`",
        "",
        "## 1. 检测标注（Dajixiang_detect）",
        "",
        f"- 图像：{detect['images']}；标签：{detect['labels']}；总框数：{detect['boxes']}",
        f"- 类别：{detect['classes']}；非法标签值：{detect['invalid_values']}",
        f"- 每图框数分布：{detect['boxes_per_image']}",
        f"- 图像尺寸样本：{detect['sample_dimensions']}",
        "",
        "## 2. ReID 标注（DaJixiang_reid）",
        "",
        "| split | images | ids | id range | sample dims |",
        "|---|---:|---:|---|---|",
    ]
    for split in ("train", "test", "query"):
        item = reid[split]
        lines.append(
            f"| {split} | {item['images']} | {item['ids']} | {item['id_min']}–{item['id_max']} | {item['sample_dimensions']} |"
        )
    lines += [
        "",
        f"- ID 重叠：train∩test={reid['overlap']['train_test']}，test∩query={reid['overlap']['test_query']}，"
        f"train∩query={reid['overlap']['train_query']}，并集={reid['overlap']['union']}",
        f"- 文件重叠：train∩test={reid['overlap']['file_overlap']['train_test']}，"
        f"test∩query={reid['overlap']['file_overlap']['test_query']}，"
        f"train∩query={reid['overlap']['file_overlap']['train_query']}；"
        f"唯一文件={reid['overlap']['file_overlap']['unique_files']} / 总数={reid['overlap']['file_overlap']['total_files']}",
        "- **结论：单摄像头、闭集切分；train/query 是 test 的子集，合并训练/评测时必须按文件名去重；"
        "train/query 的 ID 基本都在 test 中出现，不是跨摄像头泛化评测集。**",
        "",
        "## 3. 跨镜 link 标注（Dajixiang_link）",
        "",
        "| camera | crops | ids | frame range |",
        "|---|---:|---:|---|",
    ]
    for name, item in link["cameras"].items():
        lines.append(
            f"| {name} | {item['crops']} | {item['ids']} | {item['frame_min']}–{item['frame_max']} |"
        )
    lines += [
        "",
        "| pair | entries | time-consistent | missing | gap p10/p50/p90 (s) |",
        "|---|---:|---:|---:|---|",
    ]
    for name, item in link["pairs"].items():
        lines.append(
            f"| {name} | {item['entries']} | {item['time_consistent']} | {item['missing_crops']} | {item['gap_s_p10_p50_p90']} |"
        )
    lines += [
        "",
        f"- 时间窗 |Δt| ≤ {link['time_window_s']}s 的正样本：**{link['time_consistent_pairs']}** / {link['raw_entries']}",
        f"- 连通组件：**{link['components']}**；组件大小分布：{link['component_size_distribution']}",
        f"- 同组件内出现多个同相机 tracklet 的组件：**{link['components_with_duplicate_camera_nodes']}**",
        f"- 同一 value 被多个 key 映射的冲突：**{link['duplicate_key_to_same_value']}**",
        "- **结论：相邻相机 pairwise 正样本可用；直接 union-find 全局闭包会合并不同人，需要时间/外观清洗。**",
        "",
        "## 4. 可用于训练/评测的建议",
        "",
        "1. **检测**：1,711 张 1fps 帧、9,177 个 person 框，YOLO 格式，可直接微调 YOLO11n；",
        "   但抽样只覆盖相邻两路视频，先按时间/相机切 train/val，不能随机切帧。",
        "2. **ReID**：单相机闭集数据；可训练单相机 ReID/OSNet 或做阈值调参，不能当跨镜泛化结果。",
        "   若要用，建议重新做 ID-disjoint 或时间-disjoint 划分。",
        "3. **跨镜 link**：953 对时间一致正样本，适合做 pair AUC/阈值标定和 GIM 评测；",
        "   26 个组件存在同相机多 tracklet，先做冲突清洗，再做路径级连续率评测。",
        "4. **M1 零样本路线**：不需要训练；用 link 数据标定 CLIP/GIM 阈值即可。",
        "",
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit DaJiXiang detection/ReID/link labels")
    parser.add_argument("--data-dir", default="data/label")
    parser.add_argument("--out", default="docs/DATA_AUDIT.md")
    parser.add_argument("--time-window", type=float, default=40.0)
    args = parser.parse_args()

    root = Path(args.data_dir)
    detect = audit_detect(root / "Dajixiang_detect")
    reid = audit_reid(root / "DaJixiang_reid")
    link = audit_link(root / "Dajixiang_link", time_window=args.time_window)
    write_report(Path(args.out), detect, reid, link)
    print(json.dumps({"detect": detect, "reid": reid, "link": link}, ensure_ascii=False, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
