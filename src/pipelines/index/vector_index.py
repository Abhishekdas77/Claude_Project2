"""HNSW vector indexes (hnswlib): one per (granularity, tenant).

A separate index per tenant makes tenant isolation structural: a query can only ever see
vectors that were added under its tenant id. Vectors must be L2-normalised (cosine).
"""
from __future__ import annotations

from typing import Callable, Sequence

import hnswlib
import numpy as np

from src.pipelines.index.embedder import GRANULARITIES, Granularity

M, EF_CONSTRUCTION, EF_SEARCH_MIN = 16, 200, 64


class HnswIndex:
    def __init__(self, ids: Sequence[str], vectors: np.ndarray, seed: int = 100) -> None:
        if len(ids) != len(vectors):
            raise ValueError("ids/vectors length mismatch")
        self.ids = list(ids)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.dim = self.vectors.shape[1]
        self._idx = hnswlib.Index(space="cosine", dim=self.dim)
        self._idx.init_index(max_elements=max(len(ids), 1), ef_construction=EF_CONSTRUCTION, M=M, random_seed=seed)
        if len(ids):
            self._idx.add_items(self.vectors, np.arange(len(ids)))
        self._pos = {i: n for n, i in enumerate(self.ids)}

    def vector(self, item_id: str) -> np.ndarray | None:
        n = self._pos.get(item_id)
        return None if n is None else self.vectors[n]

    def search(self, q: np.ndarray, k: int, accept: Callable[[str], bool] | None = None) -> list[tuple[str, float]]:
        """(id, cosine similarity) best-first. `accept` post-filters (e.g. node type)."""
        n = len(self.ids)
        if n == 0 or k <= 0:
            return []
        want = n if accept else min(k, n)  # with a filter, over-fetch everything (indexes are small)
        self._idx.set_ef(max(EF_SEARCH_MIN, want))
        labels, dists = self._idx.knn_query(np.asarray(q, dtype=np.float32).reshape(1, -1), k=want)
        out = [(self.ids[int(l)], float(1.0 - d)) for l, d in zip(labels[0], dists[0])]
        if accept:
            out = [(i, s) for i, s in out if accept(i)]
        return out[:k]


class VectorStore:
    """granularity -> tenant -> HnswIndex."""

    def __init__(self) -> None:
        self._i: dict[str, dict[str, HnswIndex]] = {g: {} for g in GRANULARITIES}

    def build(self, granularity: Granularity, tenant_id: str, ids: Sequence[str], vectors: np.ndarray) -> None:
        if not tenant_id:
            raise ValueError("tenant_id is required")
        if len(ids):
            self._i[granularity][tenant_id] = HnswIndex(ids, vectors)

    def search(self, granularity: Granularity, tenant_id: str, q: np.ndarray, k: int,
               accept: Callable[[str], bool] | None = None) -> list[tuple[str, float]]:
        if not tenant_id:
            raise ValueError("tenant_id is required")
        idx = self._i[granularity].get(tenant_id)
        return idx.search(q, k, accept) if idx else []

    def vector(self, granularity: Granularity, tenant_id: str, item_id: str) -> np.ndarray | None:
        idx = self._i[granularity].get(tenant_id)
        return idx.vector(item_id) if idx else None

    def export(self, granularity: Granularity, tenant_id: str) -> tuple[list[str], np.ndarray]:
        idx = self._i[granularity].get(tenant_id)
        return (list(idx.ids), idx.vectors) if idx else ([], np.zeros((0, 0), dtype=np.float32))

    def size(self, granularity: Granularity, tenant_id: str | None = None) -> int:
        d = self._i[granularity]
        return len(d[tenant_id].ids) if tenant_id and tenant_id in d else (0 if tenant_id else sum(len(i.ids) for i in d.values()))
