from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np

from vlzsreid.core.config import EmbeddingConfig, TopologyConfig
from vlzsreid.core.types import CameraConfig
from vlzsreid.embedding.base import build_embedder
from vlzsreid.identity.topology import Topology
from vlzsreid.retrieval.tcfg import spatial_kernel, time_kernel

CROP_RE = re.compile(r"^(\d+)_frame_(\d+)_ID_(\d+)\.jpg$")
JSON_RE = re.compile(r"camera(\d+)_(\d+)\.json$")


def load_tracklets(crops_root: Path) -> dict[tuple[int, int], list[tuple[int, str]]]:
    tracklets: dict[tuple[int, int], list[tuple[int, str]]] = collections.defaultdict(list)
    for camera_dir in sorted(crops_root.glob("camera_*")):
        match = re.match(r"camera_(\d+)", camera_dir.name)
        if not match:
            continue
        camera = int(match.group(1))
        for path in camera_dir.glob("*.jpg"):
            crop_match = CROP_RE.match(path.name)
            if not crop_match:
                continue
            frame = int(crop_match.group(2))
            track_id = int(crop_match.group(3))
            tracklets[(camera, track_id)].append((frame, str(path)))
    for key in tracklets:
        tracklets[key].sort()
    return dict(tracklets)


class UnionFind:
    def __init__(self):
        self.parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_pairs(
    link_root: Path,
    tracklets: dict[tuple[int, int], list[tuple[int, str]]],
    *,
    fps: float,
    time_window: float,
    exclude_conflicts: bool,
):
    label_root = link_root / "link_label"
    positives = []
    uf = UnionFind()
    for json_path in sorted(label_root.glob("camera*.json")):
        match = JSON_RE.match(json_path.name)
        if not match:
            continue
        cam_a, cam_b = int(match.group(1)), int(match.group(2))
        mapping = json.loads(json_path.read_text(encoding="utf-8"))
        for key, value in mapping.items():
            a_key, b_key = (cam_a, int(key)), (cam_b, int(value))
            if a_key not in tracklets or b_key not in tracklets:
                continue
            a_frames = tracklets[a_key]
            b_frames = tracklets[b_key]
            gap = (b_frames[0][0] - a_frames[-1][0]) / fps
            if abs(gap) > time_window:
                continue
            positives.append(
                {
                    "a": a_key,
                    "b": b_key,
                    "gap": float(gap),
                }
            )
            uf.union(a_key, b_key)

    if exclude_conflicts:
        value_counts = collections.Counter(item["b"] for item in positives)
        positives = [item for item in positives if value_counts[item["b"]] == 1]
    return positives, uf


def sample_negatives(
    positives,
    tracklets,
    uf: UnionFind,
    *,
    fps: float,
    time_window: float,
    max_negatives: int,
    seed: int,
    negatives_per_positive: int = 2,
):
    rng = random.Random(seed)
    by_camera: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    for key in tracklets:
        by_camera[key[0]].append(key)
    linked = {(item["a"], item["b"]) for item in positives}
    positives_set = set(linked)

    def component(key):
        return uf.find(key) if key in uf.parent else key

    negatives = []
    for item in positives:
        a, b = item["a"], item["b"]
        for _ in range(negatives_per_positive):
            if len(negatives) >= max_negatives:
                return negatives
            # Same gate B, different person.
            candidates_b = by_camera[b[0]]
            if not candidates_b:
                continue
            for _try in range(25):
                b_neg = rng.choice(candidates_b)
                if b_neg == b or (a, b_neg) in positives_set:
                    continue
                if component(a) == component(b_neg):
                    continue
                gap = (tracklets[b_neg][0][0] - tracklets[a][-1][0]) / fps
                if abs(gap) > time_window:
                    continue
                negatives.append({"a": a, "b": b_neg, "gap": float(gap)})
                break
            # Same gate A, different person.
            candidates_a = by_camera[a[0]]
            if not candidates_a:
                continue
            for _try in range(25):
                a_neg = rng.choice(candidates_a)
                if a_neg == a or (a_neg, b) in positives_set:
                    continue
                if component(a_neg) == component(b):
                    continue
                gap = (tracklets[b][0][0] - tracklets[a_neg][-1][0]) / fps
                if abs(gap) > time_window:
                    continue
                negatives.append({"a": a_neg, "b": b, "gap": float(gap)})
                break
    return negatives


def embed_tracklets(
    keys,
    tracklets,
    embedder,
    *,
    max_crops: int,
    batch_size: int,
) -> dict[tuple[int, int], np.ndarray]:
    out: dict[tuple[int, int], np.ndarray] = {}
    pending_images = []
    pending_keys = []
    sums: dict[tuple[int, int], np.ndarray] = {}
    counts: dict[tuple[int, int], int] = collections.Counter()

    def flush():
        nonlocal pending_images, pending_keys
        if not pending_images:
            return
        vecs = embedder.encode_images(pending_images)
        for key, vec in zip(pending_keys, vecs):
            arr = np.asarray(vec, dtype=np.float32)
            if key not in sums:
                sums[key] = np.zeros_like(arr)
            sums[key] += arr
            counts[key] += 1
        pending_images = []
        pending_keys = []

    for key in keys:
        frames = tracklets[key]
        if not frames:
            continue
        if len(frames) <= max_crops:
            selected = frames
        else:
            indices = np.linspace(0, len(frames) - 1, max_crops).astype(int)
            selected = [frames[i] for i in indices]
        for _frame, path in selected:
            image = cv2.imread(path)
            if image is None:
                continue
            pending_images.append(image)
            pending_keys.append(key)
            if len(pending_images) >= batch_size:
                flush()
    flush()

    for key, vec_sum in sums.items():
        vec = vec_sum / max(1, counts[key])
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        out[key] = vec.astype(np.float32)
    return out


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    sorted_scores = np.sort(scores)
    unique, inverse = np.unique(scores, return_inverse=True)
    ranks_unique = np.array(
        [
            (np.searchsorted(sorted_scores, value, side="left") + np.searchsorted(sorted_scores, value, side="right") + 1)
            / 2.0
            for value in unique
        ]
    )
    ranks = ranks_unique[inverse]
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _best_threshold(pos: np.ndarray, neg: np.ndarray) -> dict:
    values = np.unique(np.concatenate([pos, neg]))
    best = {"threshold": 0.0, "accuracy": 0.0, "tpr": 0.0, "fpr": 0.0, "youden": -1.0}
    for threshold in values:
        tpr = float(np.mean(pos >= threshold)) if len(pos) else 0.0
        fpr = float(np.mean(neg >= threshold)) if len(neg) else 0.0
        accuracy = float((np.sum(pos >= threshold) + np.sum(neg < threshold)) / max(1, len(pos) + len(neg)))
        youden = tpr - fpr
        if youden > best["youden"]:
            best = {
                "threshold": float(threshold),
                "accuracy": accuracy,
                "tpr": tpr,
                "fpr": fpr,
                "youden": youden,
            }
    return best


def _tpr_at_fpr(pos: np.ndarray, neg: np.ndarray, fpr_target: float) -> dict:
    if len(neg) == 0:
        return {"fpr": fpr_target, "threshold": 0.0, "tpr": 0.0, "actual_fpr": 0.0}
    threshold = float(np.quantile(neg, 1.0 - fpr_target))
    tpr = float(np.mean(pos >= threshold)) if len(pos) else 0.0
    actual_fpr = float(np.mean(neg >= threshold))
    return {
        "fpr": float(fpr_target),
        "threshold": threshold,
        "tpr": tpr,
        "actual_fpr": actual_fpr,
    }


def evaluate(name: str, pos: np.ndarray, neg: np.ndarray) -> dict:
    return {
        "name": name,
        "positives": int(len(pos)),
        "negatives": int(len(neg)),
        "pos_mean": round(float(np.mean(pos)), 4) if len(pos) else None,
        "pos_median": round(float(np.median(pos)), 4) if len(pos) else None,
        "neg_mean": round(float(np.mean(neg)), 4) if len(neg) else None,
        "neg_median": round(float(np.median(neg)), 4) if len(neg) else None,
        "auc": round(_auc(pos, neg), 4),
        "best": _best_threshold(pos, neg),
        "tpr_at_fpr_1pct": _tpr_at_fpr(pos, neg, 0.01),
        "tpr_at_fpr_5pct": _tpr_at_fpr(pos, neg, 0.05),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate CLIP/GIM pairwise matching on link labels")
    parser.add_argument("--link-dir", default="data/label/Dajixiang_link")
    parser.add_argument("--backend", default="auto", choices=["auto", "clip", "mock"])
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--head-checkpoint", default=None, help="Optional trained ReID head for CLIP features")
    parser.add_argument("--use-safetensors", default="auto", choices=["auto", "true", "false"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--time-window", type=float, default=40.0)
    parser.add_argument("--max-positives", type=int, default=1000)
    parser.add_argument("--max-negatives", type=int, default=2000)
    parser.add_argument("--max-crops-per-tracklet", type=int, default=4)
    parser.add_argument("--exclude-conflicts", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="docs/LINK_EVAL.md")
    parser.add_argument("--json-out", default="docs/LINK_EVAL.json")
    parser.add_argument(
        "--pairs-out",
        default=None,
        help="Optional JSON export of positive/negative pair crops (for training a link model)",
    )
    args = parser.parse_args()

    link_root = Path(args.link_dir)
    tracklets = load_tracklets(link_root / "crops")
    positives, uf = build_pairs(
        link_root,
        tracklets,
        fps=args.fps,
        time_window=args.time_window,
        exclude_conflicts=args.exclude_conflicts,
    )
    positives = positives[: args.max_positives]
    negatives = sample_negatives(
        positives,
        tracklets,
        uf,
        fps=args.fps,
        time_window=args.time_window,
        max_negatives=args.max_negatives,
        seed=args.seed,
    )
    print(f"tracklets={len(tracklets)} positives={len(positives)} negatives={len(negatives)}")
    use_safetensors = None if args.use_safetensors == "auto" else args.use_safetensors == "true"

    keys = sorted({item["a"] for item in positives + negatives} | {item["b"] for item in positives + negatives})
    embedder = build_embedder(
        EmbeddingConfig(
            backend=args.backend,
            model=args.model,
            device=args.device,
            batch_size=args.batch_size,
            allow_mock=True,
            head_checkpoint=args.head_checkpoint,
            use_safetensors=use_safetensors,
            local_files_only=args.local_files_only,
        )
    )
    print(f"embedder={embedder.name} dim={embedder.dim}")
    if args.backend == "clip" and embedder.name.startswith("mock"):
        print("WARNING: CLIP requested but mock fallback was used; metrics are not meaningful.")
    embeddings = embed_tracklets(
        keys,
        tracklets,
        embedder,
        max_crops=args.max_crops_per_tracklet,
        batch_size=max(args.batch_size, 8),
    )
    print(f"embedded tracklets={len(embeddings)}")

    camera_ids = sorted({key[0] for key in tracklets})
    cameras = [
        CameraConfig(f"camera_{camera:03d}", f"synthetic:{camera}", location=(float(i * 10), 0.0))
        for i, camera in enumerate(camera_ids)
    ]
    topology = Topology(
        cameras,
        TopologyConfig(
            enabled=True,
            auto_line=True,
            line_distance_m=10.0,
            line_time_min=-args.time_window,
            line_time_max=args.time_window,
            line_sigma_s=max(10.0, args.time_window / 2.0),
            mu_s=10.0,
            sigma_s=5.0,
            time_slack_s=5.0,
        ),
    )

    def score(items, time_aware: bool) -> np.ndarray:
        out = []
        for item in items:
            a, b = item["a"], item["b"]
            if a not in embeddings or b not in embeddings:
                continue
            cos = float(np.dot(embeddings[a], embeddings[b]))
            if not time_aware:
                out.append(cos)
                continue
            prior = topology.prior(f"camera_{a[0]:03d}", f"camera_{b[0]:03d}")
            kt = time_kernel(
                item["gap"],
                prior.min_time,
                prior.max_time,
                prior.sigma_time,
                slack=topology.config.time_slack_s,
            )
            ks = spatial_kernel(prior.distance_m, mu_s=topology.config.mu_s, sigma_s=topology.config.sigma_s)
            out.append(cos * kt * ks)
        return np.asarray(out, dtype=np.float32)

    pos_raw = score(positives, False)
    neg_raw = score(negatives, False)
    pos_gim = score(positives, True)
    neg_gim = score(negatives, True)
    results = {
        "config": {
            "embedder": embedder.name,
            "dim": embedder.dim,
            "backend": args.backend,
            "time_window_s": args.time_window,
            "exclude_conflicts": args.exclude_conflicts,
            "positives": len(positives),
            "negatives": len(negatives),
        },
        "raw_cosine": evaluate("raw_cosine", pos_raw, neg_raw),
        "time_aware": evaluate("time_aware", pos_gim, neg_gim),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.pairs_out:
        def selected_paths(key):
            frames = tracklets.get(key, [])
            if not frames:
                return []
            if len(frames) <= args.max_crops_per_tracklet:
                chosen = frames
            else:
                indices = np.linspace(0, len(frames) - 1, args.max_crops_per_tracklet).astype(int)
                chosen = [frames[i] for i in indices]
            return [path for _frame, path in chosen]

        def enrich(items):
            return [
                {
                    **item,
                    "a": list(item["a"]),
                    "b": list(item["b"]),
                    "a_crops": selected_paths(item["a"]),
                    "b_crops": selected_paths(item["b"]),
                }
                for item in items
            ]

        pairs_path = Path(args.pairs_out)
        pairs_path.parent.mkdir(parents=True, exist_ok=True)
        pairs_path.write_text(
            json.dumps(
                {"positives": enrich(positives), "negatives": enrich(negatives)},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {pairs_path}")

    def row(item):
        best = item["best"]
        return (
            f"| {item['name']} | {item['pos_mean']} | {item['neg_mean']} | {item['auc']} | "
            f"{best['threshold']:.3f} | {best['accuracy']:.3f} | {best['tpr']:.3f} | {best['fpr']:.3f} | "
            f"{item['tpr_at_fpr_1pct']['tpr']:.3f} | {item['tpr_at_fpr_5pct']['tpr']:.3f} |"
        )

    lines = [
        "# 跨镜 pairwise 评测（link labels）",
        "",
        f"- Embedder: `{embedder.name}` (dim={embedder.dim})",
        f"- Positives: {len(positives)}；Negatives: {len(negatives)}；时间窗: ±{args.time_window}s",
        f"- exclude_conflicts: {args.exclude_conflicts}",
        "",
        "| score | pos mean | neg mean | AUC | best τ | acc | TPR | FPR | TPR@FPR1% | TPR@FPR5% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        row(results["raw_cosine"]),
        row(results["time_aware"]),
        "",
        "> 这是相邻相机 pairwise 评测；路径级连续率还需要在视频在线跑通后按 GT 路线统计。",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"wrote {out_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
