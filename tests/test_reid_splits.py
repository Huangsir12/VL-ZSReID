from scripts.prepare_reid_data import split_reid


def _items():
    items = []
    for idx in range(50):
        items.append(
            {
                "path": f"/tmp/img_{idx}.jpg",
                "id": idx // 2,
                "frame": idx * 25,
                "original_split": "train" if idx < 25 else "test",
            }
        )
    return items


def test_id_disjoint_split_has_no_shared_ids():
    splits = split_reid(_items(), mode="id-disjoint", seed=0, val_ratio=0.2, test_ratio=0.2, gap=0)
    train_ids = {item["id"] for item in splits["train"]}
    val_ids = {item["id"] for item in splits["val"]}
    test_ids = {item["id"] for item in splits["test"]}
    assert train_ids and val_ids and test_ids
    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == len(_items())


def test_time_disjoint_split_has_gap():
    splits = split_reid(_items(), mode="time-disjoint", seed=0, val_ratio=0.2, test_ratio=0.2, gap=2)
    frames = [item["frame"] for split in ("train", "val", "test") for item in splits[split]]
    assert frames == sorted(frames)
    train_max = max(item["frame"] for item in splits["train"])
    val_min = min(item["frame"] for item in splits["val"])
    val_max = max(item["frame"] for item in splits["val"])
    test_min = min(item["frame"] for item in splits["test"])
    assert val_min > train_max
    assert test_min > val_max
