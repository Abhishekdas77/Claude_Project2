import json

import pytest

from src.pipelines.index import HybridRetriever, IndexPersistence
from src.pipelines.index.hybrid_retriever import RetrievalResult, ScoredChunk, TenantIsolationError
from src.pipelines.ingest.models import Chunk
from src.storage.blob import LocalBlobStore
from src.storage.cosmos import InMemoryDocumentStore
from tests.index.conftest import SETTINGS

QUERIES = [  # each tenant is queried with text that names the OTHER tenant's entities/markers
    "rifampin atorvastatin CYP3A4 BRAVO-ONLY-MARKER-9876 metformin prior authorization",
    "amiodarone warfarin CYP2C9 ALPHA-ONLY-MARKER-1234",
]


def test_retrieval_never_crosses_tenants(two_tenants):
    state, _, emb = two_tenants
    r = HybridRetriever(state, emb, settings=SETTINGS)
    for tenant, other in (("TEN_A", "TEN_B"), ("TEN_B", "TEN_A")):
        for q in QUERIES + ["what is the policy?", "everything"]:
            res = r.retrieve(tenant, q, max_hops=3, top_k_chunks=10)
            assert res.chunks, "tenant should still get its own data"
            assert all(c.chunk.tenant_id == tenant and c.chunk.doc_id.startswith(tenant[-1].lower()) for c in res.chunks)
            blob = json.dumps([c.chunk.text for c in res.chunks] + [t.text() for t in res.triples] + [x[1] for x in res.communities])
            marker = "BRAVO-ONLY" if tenant == "TEN_A" else "ALPHA-ONLY"
            assert marker not in blob
            for tr in res.triples:
                assert state.graph.get_edge(tenant, tr.edge_id) is not None
                assert state.graph.get_edge(other, tr.edge_id) is None
            assert all(s in {n.node_id for n in state.graph.nodes(tenant)} for s, _ in res.seeds)


def test_unknown_tenant_gets_nothing_and_empty_tenant_rejected(two_tenants):
    state, _, emb = two_tenants
    r = HybridRetriever(state, emb, settings=SETTINGS)
    res = r.retrieve("TEN_Z", "warfarin amiodarone")
    assert res.chunks == [] and res.triples == [] and res.seeds == []
    with pytest.raises(ValueError):
        r.retrieve("", "warfarin")


def test_isolation_guard_trips_on_foreign_data(two_tenants):
    state, _, emb = two_tenants
    r = HybridRetriever(state, emb, settings=SETTINGS)
    foreign = next(iter(state.chunks["TEN_B"].values()))
    bad = RetrievalResult("TEN_A", "q", {}, [], [], [ScoredChunk(foreign, 1.0)], [])
    with pytest.raises(TenantIsolationError):
        r._assert_isolated(bad)


def test_persistence_roundtrip_and_cosmos_partitions(two_tenants, tmp_path):
    state, _, emb = two_tenants
    docs, blob = InMemoryDocumentStore(persist_dir=tmp_path / "cosmos"), LocalBlobStore(tmp_path / "blob")
    counts = IndexPersistence(docs, blob, SETTINGS).save(state)
    assert counts["graph_nodes"] and counts["graph_edges"] and counts["chunks"] and counts["embeddings"]
    # every stored doc is in the partition it claims, for all 6 container types we write
    for container in ("graph_nodes", "graph_edges", "chunks", "embeddings"):
        for t in ("TEN_A", "TEN_B"):
            rows = docs.query(container, t)
            assert rows and all(r["hospital_tenant_id"] == t for r in rows)
    a_ids = {r["id"] for r in docs.query("chunks", "TEN_A")}
    assert a_ids.isdisjoint({r["id"] for r in docs.query("chunks", "TEN_B")})
    assert docs.get("chunks", next(iter(a_ids)), "TEN_B") is None
    # node docs carry adjacency lists
    warf = docs.get("graph_nodes", "DRUG:warfarin", "TEN_A")
    assert {a["relation"] for a in warf["adjacency"]["out"] + warf["adjacency"]["in"]} >= {"METABOLIZED_BY", "INTERACTS_WITH"}
    assert docs.get("graph_nodes", "DRUG:warfarin", "TEN_B") is None
    # blob snapshots
    assert blob.exists(SETTINGS.azure_blob_container_snapshots, "TEN_A/graph_snapshot_latest.json")
    snap = json.loads(blob.get(SETTINGS.azure_blob_container_snapshots, "TEN_A/graph_snapshot_latest.json"))
    assert snap["tenant_id"] == "TEN_A" and all(n["tenant_id"] == "TEN_A" for n in snap["nodes"])

    # reload from a fresh process-like store (files) and a single tenant only
    reloaded = IndexPersistence(InMemoryDocumentStore(persist_dir=tmp_path / "cosmos"), blob, SETTINGS).load(["TEN_A"])
    assert reloaded.tenants() == ["TEN_A"] and "TEN_B" not in reloaded.chunks
    assert reloaded.graph.to_snapshot("TEN_A")["edges"] == state.graph.to_snapshot("TEN_A")["edges"]
    q = "amiodarone warfarin CYP2C9"
    r1 = HybridRetriever(state, emb, settings=SETTINGS).retrieve("TEN_A", q)
    r2 = HybridRetriever(reloaded, emb, settings=SETTINGS).retrieve("TEN_A", q)
    assert r1.chunk_ids == r2.chunk_ids and [t.edge_id for t in r1.triples] == [t.edge_id for t in r2.triples]
    assert HybridRetriever(reloaded, emb, settings=SETTINGS).retrieve("TEN_B", q).chunks == []


def test_hyperparameters_are_respected(two_tenants):
    state, _, emb = two_tenants
    r = HybridRetriever(state, emb, settings=SETTINGS)
    q = "amiodarone warfarin CYP2C9"
    assert len(r.retrieve("TEN_A", q, top_k_edges=2).triples) <= 2
    h1 = r.retrieve("TEN_A", q, max_hops=1)
    h3 = r.retrieve("TEN_A", q, max_hops=3)
    assert max(t.hop for t in h1.triples) == 1 and h3.stats["candidate_edges"] >= h1.stats["candidate_edges"]
    assert h1.stats["tokens_after"] <= h1.stats["tokens_before"]
    with pytest.raises(ValueError):
        r.retrieve("TEN_A", q, max_hops=4)


# ------------------------------------------------------------------ synthetic corpus end-to-end
def test_corpus_index_stats_and_pointers(corpus_state):
    state, stats, _ = corpus_state
    assert set(stats["tenants"]) == {"HOSP_A", "HOSP_B", "HOSP_C"}
    assert stats["docs"] == 38 and stats["chunks"] > 60 and stats["edges"] > 40 and stats["communities"] > 0
    for t in state.tenants():
        chunks = state.chunks[t]
        assert all(c.tenant_id == t for c in chunks.values())
        for n in state.graph.nodes(t):  # entity -> chunk pointers resolve inside the tenant
            assert set(n.chunk_ids) <= set(chunks)
        for e in state.graph.edges(t):  # edge provenance resolves inside the tenant
            assert set(e.provenance) <= set(chunks)
        for c in state.communities[t].values():
            assert set(c.node_ids) <= {n.node_id for n in state.graph.nodes(t)} and c.summary
        assert state.vectors.size("chunk", t) == len(chunks)


def test_corpus_multihop_traversal_reaches_chain(corpus_state):
    state, _, emb = corpus_state
    r = HybridRetriever(state, emb, settings=SETTINGS)
    res = r.retrieve("HOSP_A", "Which anticoagulant is metabolized by an enzyme fluconazole inhibits and needs renal dose adjustment? fluconazole", max_hops=3)
    edges = {(t.head, t.relation, t.tail) for t in res.triples}
    assert ("DRUG:fluconazole", "INHIBITS_ENZYME", "ENZYME:cyp3a4") in edges
    assert ("DRUG:apixaban", "METABOLIZED_BY", "ENZYME:cyp3a4") in edges
    assert all(t.hop <= 3 for t in res.triples)
    assert res.stats["token_reduction_pct"] >= 0
