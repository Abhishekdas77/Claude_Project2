import time

import fakeredis
import pytest

from src.config import Settings
from src.optimization.pruning import dedupe_triples, prune_subgraph
from src.optimization.semantic_cache import SemanticCache
from src.optimization.token_ledger import TokenLedger
from src.pipelines.index.embedder import HashEmbedder
from src.pipelines.ingest.tokens import count_tokens


def T(eid, h, rel, t, score, hop=1, chunks=("c1",), doc="d1"):
    return {"edge_id": eid, "head": h, "head_name": h, "relation": rel, "tail": t, "tail_name": t, "score": score, "hop": hop,
            "chunk_ids": list(chunks), "doc_ids": [doc], "sources": [f"[Source: {doc} | {eid}]"]}


def C(cid, text="x " * 40):
    return {"chunk_id": cid, "doc_id": "d1", "section": "S", "text": text}


# ---------------------------------------------------------------- pruning
def test_dedupe_merges_duplicates_and_symmetric_pairs_keeping_best_and_drops_uncitable():
    ts = [T("e1", "A", "INTERACTS_WITH", "B", 0.5), T("e2", "B", "INTERACTS_WITH", "A", 0.9),
          T("e3", "A", "INHIBITS_ENZYME", "B", 0.4), T("e4", "A", "INHIBITS_ENZYME", "B", 0.3),
          {**T("e5", "X", "TREATS", "Y", 1.0), "sources": [], "doc_ids": []}]
    out = dedupe_triples(ts)
    assert [t["edge_id"] for t in out] == ["e2", "e3"]          # symmetric merged (best kept); directed dup merged; uncitable gone


def test_prune_topk_budget_and_exact_token_accounting():
    sub = {"triples": [T(f"e{i}", f"N{i}", "TREATS", f"M{i}", 1 - i / 100, chunks=("c1" if i < 5 else "c2",)) for i in range(30)] + [T("e0", "N0", "TREATS", "M0", 0.1)],
           "chunks": [C("c1"), C("c2"), C("c3")]}
    r = prune_subgraph(sub, top_k_edges=5, token_budget=1000)
    assert len(r.triples) == 5 and r.stats["triples_deduped"] == 1
    assert [c["chunk_id"] for c in r.chunks] == ["c1"]           # c2/c3 are not cited by a surviving triple
    assert r.tokens_after == count_tokens(r.context) < r.tokens_before and 0 < r.reduction_pct < 100
    tiny = prune_subgraph(sub, top_k_edges=30, token_budget=60)
    assert tiny.tokens_after <= 60                                # hard token budget


def test_prune_empty():
    r = prune_subgraph({"triples": [], "chunks": []}, 5, 100)
    assert (r.tokens_before, r.tokens_after, r.reduction_pct, r.context) == (0, 0, 0.0, "")


# ---------------------------------------------------------------- semantic cache
def mk(ttl=60, **kw):
    return SemanticCache(fakeredis.FakeRedis(decode_responses=True), HashEmbedder(), ttl_s=ttl, settings=Settings(_env_file=None), **kw)


PAYLOAD = {"answer": "a", "subgraph": {"triples": []}, "context": "ctx"}


def test_cache_hit_requires_threshold_entities_and_tenant_and_counts():
    c = mk()
    q = "why does fluconazole raise the inr with warfarin"
    assert c.lookup("A", q, ["E1"]) is None                                       # miss 1 (empty)
    c.store("A", q, PAYLOAD, ["E1"])
    hit = c.lookup("A", q + "?", ["E1"])                                           # hit 1
    assert hit and hit.similarity >= 0.94 and hit.payload["context"] == "ctx" and "subgraph" in hit.payload
    assert c.lookup("A", q, ["E2"]) is None                                       # miss 2: same text, different entities
    assert c.lookup("A", "completely unrelated question about billing", ["E1"]) is None   # miss 3: below 0.94
    assert c.lookup("B", q, ["E1"]) is None                                       # tenant isolation (B's own miss)
    a, b = c.stats("A"), c.stats("B")
    assert (a["hits"], a["misses"], a["hit_rate"], a["entries"]) == (1, 3, 0.25, 1)
    assert (b["hits"], b["misses"], b["entries"]) == (0, 1, 0)
    assert c.r.keys("sc:*") == ["sc:A"]                                           # keys are tenant-scoped


def test_cache_ttl_expiry_and_eviction_and_invalidate(monkeypatch):
    c = mk(ttl=10, max_entries=2)
    c.store("A", "alpha beta gamma", PAYLOAD)
    assert c.lookup("A", "alpha beta gamma")
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + 11)
    assert c.lookup("A", "alpha beta gamma") is None and c.stats("A")["entries"] == 0   # expired entry purged
    monkeypatch.setattr(time, "time", real)
    for i in range(4):
        c.store("A", f"query number {i} words{i}", PAYLOAD)
    assert c.stats("A")["entries"] == 2
    c.invalidate("A")
    assert c.stats("A")["entries"] == 0 and c.stats("A")["hits"] == 1             # counters survive invalidation


def test_cache_threshold_is_live_from_settings():
    s = Settings(_env_file=None, cache_threshold=0.999)
    c = SemanticCache(fakeredis.FakeRedis(decode_responses=True), HashEmbedder(), settings=s)
    c.store("A", "alpha beta gamma delta", PAYLOAD)
    assert c.lookup("A", "alpha beta gamma delta epsilon") is None
    s.cache_threshold = 0.5
    assert c.lookup("A", "alpha beta gamma delta epsilon")


# ---------------------------------------------------------------- ledger
def test_ledger_exact_pct_cumulative_rolling_and_negative():
    L = TokenLedger(window=3)
    e = L.record("A", 1000, 600)
    assert e["reduction_pct"] == 40.0 and e["saved_tokens"] == 400
    L.record("A", 1000, 0, cache_hit=True)                       # 100%
    L.record("B", 100, 150)                                      # -50% (exact, not clamped)
    snap = L.snapshot()
    assert snap["queries"] == 3 and snap["baseline_tokens"] == 2100 and snap["optimized_tokens"] == 750
    assert snap["cumulative_reduction_pct"] == round((2100 - 750) / 2100 * 100, 2) and snap["cache_hits"] == 1
    assert L.rolling_avg_pct() == round((40 + 100 - 50) / 3, 2)
    L.record("A", 100, 90)                                       # window of 3 drops the first entry
    assert L.rolling_avg_pct() == round((100 - 50 + 10) / 3, 2) and L.snapshot()["queries"] == 4
    assert snap["by_tenant"]["B"]["reduction_pct"] == -50.0
    assert TokenLedger().rolling_avg_pct() == 0.0 and TokenLedger().record("A", 0, 0)["reduction_pct"] == 0.0


# ---------------------------------------------------------------- sentence-level chunk compression (opt-in)
def test_compress_chunk_keeps_relevant_sentences_in_order_and_never_empties():
    from src.optimization.pruning import compress_chunk
    c = C("c1", "Alpha is a drug. Warfarin interacts with fluconazole. Weather is nice. Fluconazole inhibits CYP2C9. Lunch is at noon.")
    score = lambda s, ents: 2.0 * sum(w in s.lower() for w in ("warfarin", "fluconazole"))     # noqa: E731
    out = compress_chunk(c, set(), score, max_sentences=3)
    assert out["text"] == "Warfarin interacts with fluconazole. Fluconazole inhibits CYP2C9." and out["compressed_from"] == 5
    assert out["chunk_id"] == "c1" and out["doc_id"] == c["doc_id"]
    none = compress_chunk(c, set(), lambda s, e: 0.0, max_sentences=3)                         # nothing relevant -> best single sentence stays
    assert none["text"] and none["text"] in c["text"]


def test_prune_with_compression_reduces_tokens_further():
    text = " ".join(f"Filler sentence number {i} about nothing." for i in range(12)) + " Warfarin interacts with fluconazole."
    sub = {"triples": [T("e1", "W", "INTERACTS_WITH", "F", 0.9)], "chunks": [C("c1", text)]}
    plain = prune_subgraph(sub, 5, 2000)
    comp = prune_subgraph(sub, 5, 2000, sentence_score=lambda s, e: 2.0 if "Warfarin" in s else 0.0)
    assert comp.tokens_after < plain.tokens_after and "Warfarin interacts" in comp.context
