"""multi_hop_subgraph_retriever: LangChain tool over the hybrid retriever (tenant comes from ToolContext)."""
from __future__ import annotations

from typing import Any

from langchain_core.tools import ToolException

from src.pipelines.index.graph_store import MAX_HOPS_LIMIT
from src.tools.context import agent_tool, current_context

MAX_SEEDS = 10


@agent_tool
def multi_hop_subgraph_retriever(seed_entities: list[str], max_hops: int = 2, query: str = "") -> dict[str, Any]:
    """Retrieve the typed knowledge-graph neighbourhood (1-3 hops) of the seed entities for the current tenant.

    seed_entities: canonical node ids or names/brands/codes (e.g. ['Coumadin', 'DRUG:amiodarone']).
    max_hops: 1-3 (may be lowered by the platform's circuit breaker; see max_hops_applied).
    query: optional question text used only to rank edges by relevance.
    Edges are pruned to the top_k_edges (15) per seed, duplicates merged. Each triple carries
    '[Source: Doc_ID | Edge_ID]' handles to cite; supporting chunks are included with their text."""
    ctx = current_context()
    if ctx.retriever is None:
        raise ToolException("retriever is not configured for this context")
    seeds = [s.strip() for s in seed_entities if isinstance(s, str) and s.strip()]
    if not seeds:
        raise ToolException("seed_entities must contain at least one non-empty entity")
    if len(seeds) > MAX_SEEDS or any(len(s) > 200 for s in seeds):
        raise ToolException(f"at most {MAX_SEEDS} seeds of <=200 characters")
    if not isinstance(max_hops, int) or not 1 <= max_hops <= MAX_HOPS_LIMIT:
        raise ToolException(f"max_hops must be an integer between 1 and {MAX_HOPS_LIMIT}")
    applied = min(max_hops, ctx.max_hops_cap) if ctx.max_hops_cap else max_hops
    extra = {"max_chunks": ctx.max_chunks} if ctx.max_chunks else {}
    r = ctx.retriever.retrieve_from_seeds(ctx.tenant_id, seeds, applied, ctx.top_k_edges, query=query or "", **extra)
    s = r.stats
    return {
        "tenant_id": r.tenant_id,
        "seeds": r.seeds, "missing_seeds": r.missing_seeds,
        "max_hops_requested": max_hops, "max_hops_applied": applied, "top_k_edges_per_seed": r.params["top_k_edges"],
        "triples": [{
            "edge_id": t.edge_id, "head": t.head, "head_name": t.head_name, "relation": t.relation, "tail": t.tail,
            "tail_name": t.tail_name, "weight": t.weight, "hop": t.hop, "score": round(t.score, 4), "seeds": t.seeds,
            "doc_ids": t.doc_ids, "chunk_ids": t.provenance, "sources": t.sources,
        } for t in r.triples],
        "chunks": [{"chunk_id": c.chunk.chunk_id, "doc_id": c.chunk.doc_id, "section": c.chunk.section_header,
                    "text": c.chunk.text, "source": f"[Source: {c.chunk.doc_id} | {c.chunk.chunk_id}]"} for c in r.chunks],
        "tokens": {"before": s["tokens_before"], "after": s["tokens_after"], "reduction_pct": s["token_reduction_pct"],
                   "baseline_chunk_tokens": s["baseline_chunk_tokens"], "included_chunk_tokens": s["included_chunk_tokens"],
                   "context_reduction_vs_chunks_pct": s["context_reduction_vs_chunks_pct"]},
        "stats": {k: s[k] for k in ("candidate_edges", "unique_candidate_edges", "kept_edges")},
        "plan": r.plan,
    }
