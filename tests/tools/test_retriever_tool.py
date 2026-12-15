import re

import pytest
from langchain_core.tools import ToolException

from src.tools import ToolContext, multi_hop_subgraph_retriever as tool_, tool_context

HANDLE = re.compile(r"^\[Source: ([^|\]]+?) \| ([^\]]+?)\]$")


def call(**kw):
    return tool_.invoke(kw)


def test_schema_has_no_tenant_argument():
    props = tool_.args_schema.model_json_schema()["properties"] if hasattr(tool_.args_schema, "model_json_schema") else tool_.args_schema["properties"]
    assert set(props) == {"seed_entities", "max_hops", "query"} and tool_.handle_tool_error


def test_returns_typed_triples_with_source_handles(ctx_a):
    r = call(seed_entities=["Coumadin"], max_hops=2)
    assert r["tenant_id"] == "HOSP_A" and r["seeds"] == ["DRUG:warfarin"] and r["missing_seeds"] == []
    assert r["triples"] and all(t["hop"] <= 2 for t in r["triples"])
    state = ctx_a.retriever.state
    for t in r["triples"]:
        assert t["sources"] and len(t["sources"]) == len(t["doc_ids"])
        for h, doc in zip(t["sources"], t["doc_ids"]):
            m = HANDLE.match(h)
            assert m and m.group(1) == doc and m.group(2) == t["edge_id"]
            assert doc.startswith("hosp_a_")  # Doc_ID of HOSP_A evidence
        for cid in t["chunk_ids"]:
            assert state.chunks["HOSP_A"][cid].doc_id in t["doc_ids"]
    assert {t["relation"] for t in r["triples"]} >= {"METABOLIZED_BY", "INTERACTS_WITH"}
    assert all(c["source"] == f"[Source: {c['doc_id']} | {c['chunk_id']}]" and c["text"] for c in r["chunks"])


def test_pruning_is_per_seed_and_duplicates_are_merged(ctx_a):
    ctx_a.top_k_edges = 3
    r = call(seed_entities=["DRUG:fluconazole", "DRUG:apixaban", "DRUG:warfarin"], max_hops=2)
    ids = [t["edge_id"] for t in r["triples"]]
    assert len(ids) == len(set(ids)), "duplicate triples must be merged"
    assert len(ids) <= 3 * 3 and r["top_k_edges_per_seed"] == 3
    per_seed = {s: sum(s in t["seeds"] for t in r["triples"]) for s in r["seeds"]}
    assert all(n >= 1 for n in per_seed.values())
    shared = [t for t in r["triples"] if len(t["seeds"]) > 1]
    assert shared and all(t["seeds"] == sorted(t["seeds"]) for t in shared)  # reached from several seeds, listed once
    assert r["stats"]["candidate_edges"] >= r["stats"]["unique_candidate_edges"] >= r["stats"]["kept_edges"] == len(ids)


def test_default_top_k_is_15_per_seed(ctx_a):
    r = call(seed_entities=["DRUG:warfarin"], max_hops=3)
    assert r["top_k_edges_per_seed"] == 15 and len(r["triples"]) <= 15
    assert r["stats"]["candidate_edges"] > 15  # pruning actually happened at 3 hops
    scores = [t["score"] for t in r["triples"]]
    assert scores == sorted(scores, reverse=True)


def test_token_counts_before_after(ctx_a):
    r = call(seed_entities=["DRUG:warfarin", "DRUG:fluconazole"], max_hops=3)
    tk = r["tokens"]
    assert tk["before"] > tk["after"] > 0
    assert tk["reduction_pct"] == pytest.approx(round((tk["before"] - tk["after"]) / tk["before"] * 100, 2))
    assert tk["baseline_chunk_tokens"] > 0 and tk["included_chunk_tokens"] > 0
    assert tk["context_reduction_vs_chunks_pct"] == pytest.approx(
        round((tk["baseline_chunk_tokens"] - (tk["after"] + tk["included_chunk_tokens"])) / tk["baseline_chunk_tokens"] * 100, 2))
    r1 = call(seed_entities=["DRUG:warfarin"], max_hops=1)   # nothing to prune at 1 hop -> 0% reduction
    assert r1["tokens"]["before"] == r1["tokens"]["after"] and r1["tokens"]["reduction_pct"] == 0.0


def test_hop_limits_and_circuit_breaker_cap(ctx_a):
    full = call(seed_entities=["DRUG:fluconazole"], max_hops=3)
    assert max(t["hop"] for t in full["triples"]) > 1 and full["max_hops_applied"] == 3
    ctx_a.max_hops_cap = 1   # SRE agent throttles traversal
    capped = call(seed_entities=["DRUG:fluconazole"], max_hops=3)
    assert capped["max_hops_requested"] == 3 and capped["max_hops_applied"] == 1
    assert {t["hop"] for t in capped["triples"]} == {1}
    for bad in (0, 4):
        assert "max_hops" in call(seed_entities=["DRUG:warfarin"], max_hops=bad)


def test_bad_input_returns_error_text_to_agent(ctx_a):
    assert "at least one" in call(seed_entities=["  "], max_hops=2)
    assert "at most" in call(seed_entities=[f"DRUG:x{i}" for i in range(11)], max_hops=2)
    r = call(seed_entities=["no such thing", "DRUG:warfarin"], max_hops=1)
    assert r["missing_seeds"] == ["no such thing"] and r["seeds"] == ["DRUG:warfarin"]
    assert call(seed_entities=["no such thing"], max_hops=1)["triples"] == []


def test_tenant_comes_from_context_and_is_isolated(retriever):
    with tool_context(ToolContext("HOSP_C", retriever=retriever)):
        c = call(seed_entities=["Xarelto"], max_hops=2)
    assert c["seeds"] == ["DRUG:rivaroxaban"] and c["triples"]
    assert all(d.startswith("hosp_c_") for t in c["triples"] for d in t["doc_ids"])
    for other in ("HOSP_A", "HOSP_B"):
        with tool_context(ToolContext(other, retriever=retriever)):
            r = call(seed_entities=["Xarelto", "DRUG:rivaroxaban"], max_hops=3)
        assert r["triples"] == [] and r["chunks"] == [] and r["missing_seeds"]
    with tool_context(ToolContext("HOSP_A", retriever=retriever)):
        a = call(seed_entities=["DRUG:warfarin"], max_hops=2)
    with tool_context(ToolContext("HOSP_B", retriever=retriever)):
        b = call(seed_entities=["DRUG:warfarin"], max_hops=2)
    assert all(d.startswith("hosp_a_") for t in a["triples"] for d in t["doc_ids"])
    assert all(d.startswith("hosp_b_") for t in b["triples"] for d in t["doc_ids"])
    assert {t["edge_id"] for t in a["triples"]} != {t["edge_id"] for t in b["triples"]}


def test_query_text_only_reranks(ctx_a):
    plain = call(seed_entities=["DRUG:fluconazole"], max_hops=2)
    ranked = call(seed_entities=["DRUG:fluconazole"], max_hops=2, query="prior authorization for apixaban")
    assert [t["score"] for t in ranked["triples"]] != [t["score"] for t in plain["triples"]]


def test_requires_context_and_retriever():
    with pytest.raises(ToolException):
        from src.tools.context import current_context
        current_context()
    out = tool_.invoke({"seed_entities": ["DRUG:warfarin"], "max_hops": 1})
    assert "no tool context" in out
    with tool_context(ToolContext("HOSP_A")):
        assert "retriever is not configured" in tool_.invoke({"seed_entities": ["DRUG:warfarin"], "max_hops": 1})
