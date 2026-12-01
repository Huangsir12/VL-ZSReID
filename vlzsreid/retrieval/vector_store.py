from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class SearchHit:
    identity_id: str
    score: float
    meta: dict[str, Any]


class NumpyVectorStore:
    """Cosine top-k over L2-normalized vectors.

    For M1 the gallery is small (hundreds to a few thousand identities), so an
    exact numpy index is simpler and more portable than FAISS. The interface is
    intentionally minimal so a FAISS/Milvus backend can replace it later.
    """

    def __init__(self, dim: int):
        self.dim = int(dim)
        self._vectors: dict[str, np.ndarray] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self._ids: list[str] = []
        self._matrix: np.ndarray | None = None
        self._dirty = True

    def __len__(self) -> int:
        return len(self._vectors)

    @property
    def ids(self) -> list[str]:
        return list(self._vectors.keys())

    def add(self, identity_id: str, vector: np.ndarray, meta: dict[str, Any] | None = None) -> None:
        self.upsert(identity_id, vector, meta or {})

    def upsert(self, identity_id: str, vector: np.ndarray, meta: dict[str, Any] | None = None) -> None:
        vector = self._normalize(vector)
        self._vectors[identity_id] = vector
        self._meta[identity_id] = dict(meta or {})
        self._dirty = True

    def update(self, identity_id: str, vector: np.ndarray, meta: dict[str, Any] | None = None) -> None:
        if identity_id not in self._vectors:
            raise KeyError(identity_id)
        self.upsert(identity_id, vector, meta if meta is not None else self._meta[identity_id])

    def update_meta(self, identity_id: str, meta: dict[str, Any]) -> None:
        self._meta[identity_id] = dict(meta)

    def remove(self, identity_id: str) -> None:
        self._vectors.pop(identity_id, None)
        self._meta.pop(identity_id, None)
        self._dirty = True

    def get(self, identity_id: str) -> tuple[np.ndarray, dict[str, Any]] | None:
        vector = self._vectors.get(identity_id)
        if vector is None:
            return None
        return vector, dict(self._meta.get(identity_id, {}))

    def search(self, query: np.ndarray, top_k: int = 64) -> list[SearchHit]:
        if not self._vectors:
            return []
        query = self._normalize(query)
        self._ensure_matrix()
        assert self._matrix is not None
        scores = self._matrix @ query
        k = min(max(1, int(top_k)), len(self._ids))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [
            SearchHit(
                identity_id=self._ids[int(i)],
                score=float(scores[int(i)]),
                meta=dict(self._meta.get(self._ids[int(i)], {})),
            )
            for i in idx
        ]

    def _ensure_matrix(self) -> None:
        if not self._dirty and self._matrix is not None:
            return
        self._ids = list(self._vectors.keys())
        if self._ids:
            self._matrix = np.stack([self._vectors[i] for i in self._ids]).astype(np.float32)
        else:
            self._matrix = None
        self._dirty = False

    def _normalize(self, vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.shape[0] != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {vector.shape[0]}")
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
        return vector.astype(np.float32, copy=False)
