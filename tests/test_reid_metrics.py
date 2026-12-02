import numpy as np

from vlzsreid.eval.reid_metrics import best_threshold, pair_auc, rank1_map


def test_pair_auc_and_threshold():
    pos = np.array([0.9, 0.8, 0.7])
    neg = np.array([0.2, 0.3, 0.4])
    assert pair_auc(pos, neg) == 1.0
    best = best_threshold(pos, neg)
    assert best["youden"] > 0.9
    assert 0.4 < best["threshold"] <= 0.7


def test_rank1_map_simple():
    gallery = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ],
        dtype=np.float32,
    )
    gallery_labels = np.array([1, 1, 2, 2])
    query = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    query_labels = np.array([1, 2])
    metrics = rank1_map(query, query_labels, gallery, gallery_labels)
    assert metrics["rank1"] == 1.0
    assert metrics["rank5"] == 1.0
    assert 0.0 < metrics["map"] <= 1.0
    assert metrics["queries"] == 2


def test_rank1_map_excludes_same_camera():
    gallery = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    gallery_labels = np.array([1, 2])
    query = np.array([[1.0, 0.0]], dtype=np.float32)
    query_labels = np.array([1])
    metrics = rank1_map(
        query,
        query_labels,
        gallery,
        gallery_labels,
        query_cameras=np.array([0]),
        gallery_cameras=np.array([0, 1]),
        exclude_same_camera=True,
    )
    assert metrics["rank1"] == 0.0  # same-camera gallery entry is masked; other entry is a different ID
