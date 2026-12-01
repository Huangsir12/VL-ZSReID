import numpy as np

from vlzsreid.retrieval.vector_store import NumpyVectorStore


def test_add_search_update_remove():
    store = NumpyVectorStore(dim=4)
    store.add("a", np.array([1, 0, 0, 0], dtype=np.float32), {"cam": "1"})
    store.add("b", np.array([0, 1, 0, 0], dtype=np.float32), {"cam": "2"})
    store.add("c", np.array([0.7, 0.7, 0, 0], dtype=np.float32), {"cam": "3"})

    hits = store.search(np.array([1, 0, 0, 0], dtype=np.float32), top_k=3)
    assert [h.identity_id for h in hits] == ["a", "c", "b"]
    assert hits[0].score > 0.99
    assert hits[0].meta["cam"] == "1"

    store.update("a", np.array([0, 0, 1, 0], dtype=np.float32), {"cam": "9"})
    hits = store.search(np.array([0, 0, 1, 0], dtype=np.float32), top_k=1)
    assert hits[0].identity_id == "a"
    assert hits[0].meta["cam"] == "9"

    store.remove("a")
    assert len(store) == 2
    assert all(h.identity_id != "a" for h in store.search(np.ones(4), top_k=5))
