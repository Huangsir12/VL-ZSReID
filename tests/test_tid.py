from vlzsreid.identity.tid import TIDCache


def test_tid_hit_miss_and_remove():
    cache = TIDCache(tau=float("inf"))
    assert cache.get("cam_01", 1, 0.0) is None
    cache.put("cam_01", 1, "P0001", 0.0)
    assert cache.get("cam_01", 1, 100.0) == "P0001"
    assert cache.get("cam_01", 2, 100.0) is None
    cache.remove("cam_01", 1)
    assert cache.get("cam_01", 1, 100.0) is None


def test_tid_staleness_window():
    cache = TIDCache(tau=10.0)
    cache.put("cam_01", 1, "P0001", 0.0)
    assert cache.get("cam_01", 1, 5.0) == "P0001"
    assert cache.get("cam_01", 1, 11.0) is None
