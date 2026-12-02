from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
from pathlib import Path

import cv2
import numpy as np

from scripts.eval_link_pairs import build_pairs, load_tracklets, sample_negatives

REID_RE = re.compile(r"_ID_(\d+)\.jpg$")
FRAME_RE = re.compile(r"frame_(\d+)")
CROP_RE = re.compile(r"^(\d+)_frame_(\d+)_ID_(\d+)\.jpg$")


def collect_reid_images(reid_dir: Path) -> list[dict]:
    """Collect unique camera_001 crops (train/query are subsets of test)."""
    seen: dict[str, dict] = {}
    for split in ("train", "test", "query"):
        for path in sorted((reid_dir / split).glob("*.jpg")):
            name = path.name
            if name in seen:
                continue
            id_match = REID_RE.search(name)
            frame_match = FRAME_RE.search(name)
            if not id_match:
                continue
            seen[name] = {
                "path": os.path.abspath(str(path)),
                "id": int(id_match.group(1)),
                "frame": int(frame_match.group(1)) if frame_match else -1,
                "original_split": split,
            }
    return list(seen.values())


def split_reid(
    items: list[dict],
    *,
    mode: str,
    seed: int,
    val_ratio: float,
    test_ratio: float,
    gap: int,
) -> dict[str, list[dict]]:
    if mode == "official":
        # Keep the provided split but dedupe (train/query are subsets of test).
        by_name = {}
        for split in ("train", "query", "test"):
            priority = {"train": 0, "query": 1, "test": 2}[split]
            for item in items:
                if item["original_split"] == split:
                    item = dict(item)
                    item["reid_split"] = split
                    by_name.setdefault(item["path"], (priority, item))
        out = {"train": [], "val": [], "test": []}
        for _priority, item in by_name.values():
            out[item["reid_split"]].append(item)
        return out

    if mode == "time-disjoint":
        ordered = sorted(items, key=lambda x: (x["frame"], x["path"]))
        n = len(ordered)
        train_end = int(n * (1.0 - val_ratio - test_ratio))
        val_end = int(n * (1.0 - test_ratio))
        return {
            "train": ordered[: max(0, train_end - gap)],
            "val": ordered[train_end + gap : max(train_end + gap, val_end - gap)],
            "test": ordered[val_end + gap :],
        }

    # ID-disjoint (default): val/test identities never seen in training.
    ids = sorted({item["id"] for item in items})
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    test_ids = set(ids[:n_test])
    val_ids = set(ids[n_test : n_test + n_val])
    train_ids = set(ids[n_test + n_val :])
    out = {"train": [], "val": [], "test": []}
    for item in items:
        if item["id"] in test_ids:
            out["test"].append(item)
        elif item["id"] in val_ids:
            out["val"].append(item)
        else:
            out["train"].append(item)
    return out


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def selected_crops(key, tracklets, max_crops: int) -> list[str]:
    frames = tracklets.get(key, [])
    if not frames:
        return []
    if len(frames) <= max_crops:
        chosen = frames
    else:
        indices = np.linspace(0, len(frames) - 1, max_crops).astype(int)
        chosen = [frames[i] for i in indices]
    return [os.path.abspath(path) for _frame, path in chosen]


def enrich_pairs(pairs, tracklets, max_crops: int) -> list[dict]:
    out = []
    for item in pairs:
        out.append(
            {
                "a": list(item["a"]),
                "b": list(item["b"]),
                "gap": float(item["gap"]),
                "a_crops": selected_crops(item["a"], tracklets, max_crops),
                "b_crops": selected_crops(item["b"], tracklets, max_crops),
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare ReID and link training data")
    parser.add_argument("--reid-dir", default="data/label/DaJixiang_reid")
    parser.add_argument("--link-dir", default="data/label/Dajixiang_link")
    parser.add_argument("--out-dir", default="data/label/reid_splits")
    parser.add_argument("--mode", default="id-disjoint", choices=["id-disjoint", "time-disjoint", "official"])
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--gap", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--link-time-window", type=float, default=40.0)
    parser.add_argument("--link-val-ratio", type=float, default=0.2)
    parser.add_argument("--max-crops-per-tracklet", type=int, default=4)
    parser.add_argument("--max-negatives", type=int, default=2000)
    parser.add_argument("--exclude-link-conflicts", action="store_true", default=True)
    parser.add_argument("--out-report", default="docs/REID_TRAINING_DATA.md")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reid_dir = Path(args.reid_dir)
    link_dir = Path(args.link_dir)

    # --- camera_001 ReID classification data ---
    items = collect_reid_images(reid_dir)
    splits = split_reid(
        items,
        mode=args.mode,
        seed=args.seed,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        gap=args.gap,
    )
    for split, split_items in splits.items():
        write_jsonl(out_dir / f"reid_{split}.jsonl", split_items)

    # --- cross-camera link pairs ---
    tracklets = load_tracklets(link_dir / "crops")
    positives, uf = build_pairs(
        link_dir,
        tracklets,
        fps=25.0,
        time_window=args.link_time_window,
        exclude_conflicts=args.exclude_link_conflicts,
    )

    components: dict[tuple[int, int], list[tuple[int, int]]] = collections.defaultdict(list)
    for node in uf.parent:
        components[uf.find(node)].append(node)
    component_ids = sorted(components.keys(), key=lambda x: (x[0], x[1]))
    rng = random.Random(args.seed + 1)
    rng.shuffle(component_ids)
    n_val = max(1, int(round(len(component_ids) * args.link_val_ratio)))
    val_components = set(component_ids[:n_val])
    train_components = set(component_ids[n_val:])

    def component_of(key):
        return uf.find(key) if key in uf.parent else key

    def is_clean(comp):
        nodes = components.get(comp, [])
        return len({cam for cam, _ in nodes}) == len(nodes)

    train_pos = [item for item in positives if component_of(item["a"]) in train_components]
    val_pos = [
        item
        for item in positives
        if component_of(item["a"]) in val_components and is_clean(component_of(item["a"]))
    ]
    train_tracklets = {
        key: value for key, value in tracklets.items() if component_of(key) in train_components
    }
    val_tracklets = {
        key: value
        for key, value in tracklets.items()
        if component_of(key) in val_components and is_clean(component_of(key))
    }
    train_neg = sample_negatives(
        train_pos,
        train_tracklets,
        uf,
        fps=25.0,
        time_window=args.link_time_window,
        max_negatives=args.max_negatives,
        seed=args.seed,
    )
    val_neg = sample_negatives(
        val_pos,
        val_tracklets,
        uf,
        fps=25.0,
        time_window=args.link_time_window,
        max_negatives=max(100, args.max_negatives // 4),
        seed=args.seed + 1,
    )

    link_train = {
        "positives": enrich_pairs(train_pos, tracklets, args.max_crops_per_tracklet),
        "negatives": enrich_pairs(train_neg, tracklets, args.max_crops_per_tracklet),
    }
    link_val = {
        "positives": enrich_pairs(val_pos, tracklets, args.max_crops_per_tracklet),
        "negatives": enrich_pairs(val_neg, tracklets, args.max_crops_per_tracklet),
    }
    (out_dir / "link_train.json").write_text(json.dumps(link_train, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "link_val.json").write_text(json.dumps(link_val, ensure_ascii=False, indent=2), encoding="utf-8")

    crop_records = []
    seen_paths = set()
    for item in link_train["positives"] + link_train["negatives"] + link_val["positives"] + link_val["negatives"]:
        for side in ("a", "b"):
            for path in item[f"{side}_crops"]:
                if path in seen_paths:
                    continue
                seen_paths.add(path)
                match = CROP_RE.match(os.path.basename(path))
                crop_records.append(
                    {
                        "path": path,
                        "camera": item[side][0],
                        "track_id": item[side][1],
                        "frame": int(match.group(2)) if match else -1,
                    }
                )
    write_jsonl(out_dir / "link_crops.jsonl", crop_records)

    stats = {
        "reid_unique_images": len(items),
        "reid_unique_ids": len({item["id"] for item in items}),
        "reid_splits": {split: len(rows) for split, rows in splits.items()},
        "reid_split_ids": {split: len({row["id"] for row in rows}) for split, rows in splits.items()},
        "link_positives": len(positives),
        "link_components": len(components),
        "link_train_pos": len(link_train["positives"]),
        "link_train_neg": len(link_train["negatives"]),
        "link_val_pos": len(link_val["positives"]),
        "link_val_neg": len(link_val["negatives"]),
        "link_crops": len(crop_records),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    report = [
        "# ReID 训练数据准备",
        "",
        f"- ReID 唯一图像：{stats['reid_unique_images']}；唯一 ID：{stats['reid_unique_ids']}",
        f"- 划分模式：`{args.mode}`；train/val/test："
        f"{stats['reid_splits']['train']} / {stats['reid_splits']['val']} / {stats['reid_splits']['test']} 图，"
        f"{stats['reid_split_ids']['train']} / {stats['reid_split_ids']['val']} / {stats['reid_split_ids']['test']} ID",
        f"- Link 正样本：{stats['link_positives']}；组件：{stats['link_components']}",
        f"- Link train：{stats['link_train_pos']} 正 / {stats['link_train_neg']} 负；"
        f"val：{stats['link_val_pos']} 正 / {stats['link_val_neg']} 负；crops：{stats['link_crops']}",
        "",
        "生成文件：",
        "",
        "- `reid_train.jsonl` / `reid_val.jsonl` / `reid_test.jsonl`",
        "- `link_train.json` / `link_val.json`",
        "- `link_crops.jsonl`（去重后的跨镜 crop，供特征提取）",
        "",
        "注意：",
        "",
        "1. ReID 标注全部来自 camera_001；ID-disjoint 模式用于单相机泛化，不是跨相机。",
        "2. Link 正样本按时间窗过滤，并按组件划分 train/val；存在歧义的组件不放入 val。",
        "3. 训练跨镜匹配时请把 `link_train.json` 作为监督，`link_val.json` 只做验证。",
        "",
    ]
    report_path = Path(args.out_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"wrote {out_dir} and {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
