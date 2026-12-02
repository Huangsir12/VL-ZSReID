from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np

from vlzsreid.eval.reid_metrics import best_threshold, pair_auc, rank1_map


def load_jsonl(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_pairs(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_features(path: Path) -> tuple[dict[str, np.ndarray], str, int]:
    data = np.load(path, allow_pickle=True)
    paths = data["paths"]
    features = np.asarray(data["features"], dtype=np.float32)
    embedder = str(data["embedder"]) if "embedder" in data else "unknown"
    lookup = {os.path.abspath(str(p)): features[i] for i, p in enumerate(paths)}
    return lookup, embedder, int(features.shape[1])


def build_reid_split(items: list[dict], lookup: dict[str, np.ndarray]):
    xs, ys, paths = [], [], []
    for item in items:
        path = os.path.abspath(item["path"])
        vec = lookup.get(path)
        if vec is None:
            continue
        xs.append(vec)
        ys.append(int(item["id"]))
        paths.append(path)
    if not xs:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64), []
    return np.stack(xs), np.asarray(ys, dtype=np.int64), paths


def tracklet_vector(crops: list[str], lookup: dict[str, np.ndarray]) -> np.ndarray | None:
    vecs = []
    for crop in crops:
        vec = lookup.get(os.path.abspath(crop))
        if vec is not None:
            vecs.append(vec)
    if not vecs:
        return None
    vec = np.mean(np.stack(vecs), axis=0)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def build_pair_arrays(pairs: dict, lookup: dict[str, np.ndarray]):
    fa, fb, labels = [], [], []
    for group, label in (("positives", 1), ("negatives", 0)):
        for item in pairs.get(group, []):
            a = tracklet_vector(item.get("a_crops", []), lookup)
            b = tracklet_vector(item.get("b_crops", []), lookup)
            if a is None or b is None:
                continue
            fa.append(a)
            fb.append(b)
            labels.append(label)
    if not fa:
        return np.zeros((0, 0), dtype=np.float32), np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return (
        np.stack(fa).astype(np.float32),
        np.stack(fb).astype(np.float32),
        np.asarray(labels, dtype=np.int64),
    )


def split_query_gallery(
    features: np.ndarray,
    labels: np.ndarray,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    q_idx: list[int] = []
    g_idx: list[int] = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        if len(indices) < 2:
            continue
        rng.shuffle(indices)
        half = max(1, len(indices) // 2)
        q_idx.extend(indices[:half].tolist())
        g_idx.extend(indices[half:].tolist())
    if not q_idx or not g_idx:
        return features[:0], labels[:0], features[:0], labels[:0]
    return features[q_idx], labels[q_idx], features[g_idx], labels[g_idx]


def sample_classification_batch(rng: np.random.Generator, labels: np.ndarray, batch_size: int):
    unique = np.unique(labels)
    n_ids = max(2, batch_size // 4)
    chosen_ids = rng.choice(unique, size=min(n_ids, len(unique)), replace=False)
    indices = []
    per_id = max(1, batch_size // max(1, len(chosen_ids)))
    for label in chosen_ids:
        pool = np.flatnonzero(labels == label)
        take = min(per_id, len(pool))
        indices.extend(rng.choice(pool, size=take, replace=take).tolist())
    rng.shuffle(indices)
    return np.asarray(indices[:batch_size], dtype=np.int64)


def batch_hard_triplet(features, labels, margin: float = 0.3):
    import torch
    import torch.nn.functional as F

    features = F.normalize(features, dim=-1)
    dist = torch.cdist(features, features, p=2)
    labels = labels.view(-1, 1)
    same = labels == labels.t()
    same.fill_diagonal_(False)
    diff = ~same
    diff.fill_diagonal_(False)
    valid_anchor = same.any(dim=1) & diff.any(dim=1)
    if not bool(valid_anchor.any()):
        return features.sum() * 0.0
    hardest_pos = (dist * same.float()).max(dim=1).values
    hardest_neg = (dist.masked_fill(~diff, 1e6)).min(dim=1).values
    loss = F.relu(hardest_pos - hardest_neg + margin)
    return loss[valid_anchor].mean()


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a ReID head on frozen CLIP features")
    parser.add_argument("--features", default="data/label/reid_features/features.npz")
    parser.add_argument("--reid-dir", default="data/label/reid_splits")
    parser.add_argument("--link-train", default="data/label/reid_splits/link_train.json")
    parser.add_argument("--link-val", default="data/label/reid_splits/link_val.json")
    parser.add_argument("--out-dir", default="runs/reid_head")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pair-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--arc-margin", type=float, default=0.3)
    parser.add_argument("--arc-scale", type=float, default=30.0)
    parser.add_argument("--tri-margin", type=float, default=0.3)
    parser.add_argument("--tri-weight", type=float, default=0.5)
    parser.add_argument("--pair-weight", type=float, default=0.5)
    parser.add_argument("--pair-negative-margin", type=float, default=0.3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0, help="Limit steps per epoch for smoke tests")
    parser.add_argument("--dry-run", action="store_true", help="Validate/load data without torch")
    args = parser.parse_args()

    features_path = Path(args.features)
    if not features_path.exists():
        raise SystemExit(f"Feature file not found: {features_path}. Run scripts.extract_clip_features first.")
    lookup, embedder, feature_dim = load_features(features_path)
    print(f"features: {len(lookup)} dim={feature_dim} embedder={embedder}")
    if embedder.startswith("mock"):
        print("WARNING: mock features were used; training metrics are only plumbing checks, not ReID accuracy.")

    reid_dir = Path(args.reid_dir)
    train_items = load_jsonl(reid_dir / "reid_train.jsonl")
    val_items = load_jsonl(reid_dir / "reid_val.jsonl")
    test_items = load_jsonl(reid_dir / "reid_test.jsonl")

    x_train, y_train, _ = build_reid_split(train_items, lookup)
    x_val, y_val, _ = build_reid_split(val_items, lookup)
    x_test, y_test, _ = build_reid_split(test_items, lookup)
    if len(x_train) == 0:
        raise SystemExit("No training features; check manifests/features.")
    train_ids = sorted(set(y_train.tolist()))
    id_to_idx = {value: idx for idx, value in enumerate(train_ids)}
    y_train_idx = np.asarray([id_to_idx[int(v)] for v in y_train], dtype=np.int64)

    link_train = build_pair_arrays(load_pairs(Path(args.link_train)), lookup)
    link_val = build_pair_arrays(load_pairs(Path(args.link_val)), lookup)
    fa_tr, fb_tr, y_pair_tr = link_train
    fa_va, fb_va, y_pair_va = link_val

    stats = {
        "embedder": embedder,
        "feature_dim": feature_dim,
        "reid_train": len(x_train),
        "reid_val": len(x_val),
        "reid_test": len(x_test),
        "train_ids": len(train_ids),
        "val_ids": len(set(y_val.tolist())),
        "test_ids": len(set(y_test.tolist())),
        "pair_train": len(fa_tr),
        "pair_train_pos": int(y_pair_tr.sum()) if len(y_pair_tr) else 0,
        "pair_val": len(fa_va),
        "pair_val_pos": int(y_pair_va.sum()) if len(y_pair_va) else 0,
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    from vlzsreid.embedding.reid_head import ReIDHead, save_head

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif args.device.isdigit():
        device = f"cuda:{args.device}"
    else:
        device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"CUDA device requested ({device}) but CUDA is not available.")
    print(f"device={device}")

    model = ReIDHead(
        in_dim=feature_dim,
        hidden_dim=args.hidden_dim,
        out_dim=args.embed_dim,
        num_classes=len(train_ids),
        arc_margin=args.arc_margin,
        arc_scale=args.arc_scale,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    x_train_t = torch.from_numpy(x_train).to(device)
    y_train_t = torch.from_numpy(y_train_idx).to(device)
    x_val_t = torch.from_numpy(x_val).to(device)
    y_val_np = y_val
    x_test_t = torch.from_numpy(x_test).to(device)
    y_test_np = y_test

    pair_train_loader = None
    if len(fa_tr):
        pair_train_ds = TensorDataset(
            torch.from_numpy(fa_tr),
            torch.from_numpy(fb_tr),
            torch.from_numpy(y_pair_tr),
        )
        pair_train_loader = DataLoader(pair_train_ds, batch_size=args.pair_batch_size, shuffle=True, drop_last=False)

    def evaluate():
        model.eval()
        with torch.inference_mode():
            val_features = F.normalize(model.forward_features(x_val_t), dim=-1).cpu().numpy() if len(x_val_t) else np.zeros((0, feature_dim))
            test_features = F.normalize(model.forward_features(x_test_t), dim=-1).cpu().numpy() if len(x_test_t) else np.zeros((0, feature_dim))
            if len(fa_va):
                za = F.normalize(model.forward_features(torch.from_numpy(fa_va).to(device)), dim=-1)
                zb = F.normalize(model.forward_features(torch.from_numpy(fb_va).to(device)), dim=-1)
                cos = (za * zb).sum(dim=1).cpu().numpy()
                pos = cos[y_pair_va == 1]
                neg = cos[y_pair_va == 0]
                auc = pair_auc(pos, neg)
                thr = best_threshold(pos, neg)
            else:
                auc, thr = 0.0, {}
        metrics = {"pair_auc": float(auc), "pair_best": thr}
        if len(val_features):
            qx, qy, gx, gy = split_query_gallery(val_features, y_val_np, seed=args.seed)
            metrics["val_reid"] = rank1_map(qx, qy, gx, gy)
        if len(test_features):
            qx, qy, gx, gy = split_query_gallery(test_features, y_test_np, seed=args.seed + 1)
            metrics["test_reid"] = rank1_map(qx, qy, gx, gy)
        model.train()
        return metrics

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_score = -1.0
    best_path = out_dir / "best.pt"
    rng = np.random.default_rng(args.seed)
    pair_iter = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        step = 0
        cls_sum, tri_sum, pair_sum = 0.0, 0.0, 0.0
        while step < max(1, len(x_train) // args.batch_size):
            if args.max_steps and step >= args.max_steps:
                break
            idx = sample_classification_batch(rng, y_train_idx, args.batch_size)
            xb = x_train_t[torch.from_numpy(idx).to(device)]
            yb = y_train_t[torch.from_numpy(idx).to(device)]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, yb)
            loss_cls = F.cross_entropy(logits, yb)
            loss_tri = batch_hard_triplet(model.forward_features(xb), yb, margin=args.tri_margin)

            loss_pair = torch.zeros((), device=device)
            if len(fa_tr):
                if pair_iter is None:
                    pair_iter = iter(pair_train_loader)
                try:
                    fa, fb, pl = next(pair_iter)
                except StopIteration:
                    pair_iter = iter(pair_train_loader)
                    fa, fb, pl = next(pair_iter)
                fa = fa.to(device)
                fb = fb.to(device)
                pl = pl.to(device)
                za = F.normalize(model.forward_features(fa), dim=-1)
                zb = F.normalize(model.forward_features(fb), dim=-1)
                cos = (za * zb).sum(dim=1)
                pos_loss = (1.0 - cos) ** 2
                neg_loss = F.relu(cos - args.pair_negative_margin) ** 2
                loss_pair = torch.where(pl == 1, pos_loss, neg_loss).mean()

            loss = loss_cls + args.tri_weight * loss_tri + args.pair_weight * loss_pair
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            cls_sum += float(loss_cls.item())
            tri_sum += float(loss_tri.item())
            pair_sum += float(loss_pair.item())
            step += 1
        scheduler.step()
        metrics = evaluate()
        record = {
            "epoch": epoch,
            "loss_cls": cls_sum / max(1, step),
            "loss_tri": tri_sum / max(1, step),
            "loss_pair": pair_sum / max(1, step),
            **metrics,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False))
        score = 0.5 * float(metrics.get("pair_auc", 0.0)) + 0.5 * float(metrics.get("val_reid", {}).get("rank1", 0.0))
        if score > best_score:
            best_score = score
            save_head(best_path, model, clip_model=embedder, extra={"epoch": epoch, "metrics": metrics})
        (out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")

    (out_dir / "metrics.json").write_text(
        json.dumps({"best_score": best_score, "history": history, "stats": stats}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"best checkpoint: {best_path}")
    print(f"metrics: {out_dir / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
