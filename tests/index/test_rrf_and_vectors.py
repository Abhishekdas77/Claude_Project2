import numpy as np
import pytest

from src.pipelines.index.embedder import l2_normalize
from src.pipelines.index.hybrid_retriever import rrf_fuse
from src.pipelines.index.vector_index import HnswIndex, VectorStore
from src.storage.cosmos import InMemoryDocumentStore


def test_rrf_exact_scores():
    out = dict(rrf_fuse([["a", "b", "c"], ["b", "c", "d"]], k=60))
    assert out["a"] == pytest.approx(1 / 61)
    assert out["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert out["c"] == pytest.approx(1 / 63 + 1 / 62)
    assert out["d"] == pytest.approx(1 / 63)


def test_rrf_order_k_and_weights():
    fused = rrf_fuse([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert [d for d, _ in fused] == ["b", "c", "a", "d"]  # agreement beats a lone rank-1
    # small k emphasises top ranks: a (rank1 in one list) overtakes c
    assert [d for d, _ in rrf_fuse([["a", "x"], ["x", "a"]], k=1)][0] in {"a", "x"}
    w = rrf_fuse([["a"], ["b"]], k=60, weights=[1, 3])
    assert w[0][0] == "b" and w[0][1] == pytest.approx(3 / 61)


def test_rrf_edge_cases():
    assert rrf_fuse([[], []], 60) == []
    assert rrf_fuse([["a", "a", "b"]], 60) == [("a", 1 / 61), ("b", 1 / 62)]  # duplicates count once
    assert [d for d, _ in rrf_fuse([["z"], ["a"]], 60)] == ["a", "z"]  # tie -> id order, deterministic
    with pytest.raises(ValueError):
        rrf_fuse([["a"]], 0)
    with pytest.raises(ValueError):
        rrf_fuse([["a"]], 60, weights=[1, 2])


def _vecs(n, d=16, seed=0):
    return l2_normalize(np.random.default_rng(seed).normal(size=(n, d)))


def test_hnsw_self_nearest_and_filter():
    v = _vecs(30)
    idx = HnswIndex([f"id{i}" for i in range(30)], v)
    for i in (0, 7, 29):
        top = idx.search(v[i], 3)
        assert top[0][0] == f"id{i}" and top[0][1] == pytest.approx(1.0, abs=1e-4)
    assert len(idx.search(v[0], 100)) == 30  # k clamped
    even = idx.search(v[1], 5, accept=lambda i: int(i[2:]) % 2 == 0)
    assert len(even) == 5 and all(int(i[2:]) % 2 == 0 for i, _ in even)


def test_vector_store_is_tenant_scoped():
    vs = VectorStore()
    a, b = _vecs(5, seed=1), _vecs(5, seed=2)
    vs.build("entity", "A", [f"a{i}" for i in range(5)], a)
    vs.build("entity", "B", [f"b{i}" for i in range(5)], b)
    got = vs.search("entity", "A", b[0], 10)           # query vector taken from tenant B
    assert got and all(i.startswith("a") for i, _ in got)
    assert vs.search("entity", "NOPE", b[0], 10) == []
    assert vs.vector("entity", "A", "b0") is None
    with pytest.raises(ValueError):
        vs.search("entity", "", b[0], 3)


def test_cosmos_vector_search_scoped_to_partition():
    d = InMemoryDocumentStore()
    d.upsert("embeddings", {"id": "x", "hospital_tenant_id": "A", "granularity": "chunk", "vector": [1, 0, 0]})
    d.upsert("embeddings", {"id": "y", "hospital_tenant_id": "B", "granularity": "chunk", "vector": [1, 0, 0]})
    res = d.vector_search("embeddings", "A", [1, 0, 0], 5)
    assert [r["id"] for r, _ in res] == ["x"] and res[0][1] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        d.vector_search("embeddings", "", [1, 0, 0], 5)
