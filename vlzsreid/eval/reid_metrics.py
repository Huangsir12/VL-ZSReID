from __future__ import annotations

import numpy as np


def _normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def pair_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = np.asarray(pos, dtype=np.float64)
    neg = np.asarray(neg, dtype=np.float64)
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
    n_pos, n_neg = float(len(pos)), float(len(neg))
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def best_threshold(pos: np.ndarray, neg: np.ndarray) -> dict:
    pos = np.asarray(pos)
    neg = np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0:
        return {"threshold": 0.0, "accuracy": 0.0, "tpr": 0.0, "fpr": 0.0, "youden": -1.0}
    values = np.unique(np.concatenate([pos, neg]))
    best = {"threshold": 0.0, "accuracy": 0.0, "tpr": 0.0, "fpr": 0.0, "youden": -1.0}
    for threshold in values:
        tpr = float(np.mean(pos >= threshold))
        fpr = float(np.mean(neg >= threshold))
        accuracy = float((np.sum(pos >= threshold) + np.sum(neg < threshold)) / (len(pos) + len(neg)))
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


def rank1_map(
    query_features: np.ndarray,
    query_labels: np.ndarray,
    gallery_features: np.ndarray,
    gallery_labels: np.ndarray,
    *,
    query_cameras: np.ndarray | None = None,
    gallery_cameras: np.ndarray | None = None,
    exclude_same_camera: bool = False,
) -> dict:
    query = _normalize(query_features)
    gallery = _normalize(gallery_features)
    query_labels = np.asarray(query_labels)
    gallery_labels = np.asarray(gallery_labels)
    if len(query) == 0 or len(gallery) == 0:
        return {"rank1": 0.0, "rank5": 0.0, "map": 0.0, "queries": 0}

    scores = query @ gallery.T
    if exclude_same_camera and query_cameras is not None and gallery_cameras is not None:
        same = np.asarray(query_cameras)[:, None] == np.asarray(gallery_cameras)[None, :]
        scores = np.where(same, -np.inf, scores)

    order = np.argsort(-scores, axis=1)
    rank1 = 0
    rank5 = 0
    ap_sum = 0.0
    valid_queries = 0
    for i in range(len(query)):
        ranked_labels = gallery_labels[order[i]]
        ranked_scores = scores[i, order[i]]
        matches = ranked_labels == query_labels[i]
        if not matches.any():
            continue
        # Ignore masked entries with -inf.
        finite = np.isfinite(ranked_scores)
        if not finite.any():
            continue
        matches = matches & finite
        if not matches.any():
            continue
        valid_queries += 1
        if matches[0]:
            rank1 += 1
        if matches[:5].any():
            rank5 += 1
        hits = np.cumsum(matches)
        positions = np.arange(1, len(matches) + 1)
        precision = np.where(matches, hits / positions, 0.0)
        ap_sum += float(precision.sum() / hits[-1])
    if valid_queries == 0:
        return {"rank1": 0.0, "rank5": 0.0, "map": 0.0, "queries": 0}
    return {
        "rank1": rank1 / valid_queries,
        "rank5": rank5 / valid_queries,
        "map": ap_sum / valid_queries,
        "queries": valid_queries,
    }
