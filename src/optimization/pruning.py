"""Subgraph pruning + top-K edge filtering + duplicate-triple removal, with exact tiktoken accounting.

    res = prune_subgraph(retriever_output, top_k_edges=15, token_budget=1500, chunk_score=fn)
    res.tokens_before / res.tokens_after / res.reduction_pct

tokens_before = the retriever output rendered as the LLM would see it *unpruned* (every returned triple + chunk);
tokens_after  = the rendered, pruned context. Same renderer on both sides, so the percentage is apples-to-apples.
Steps: drop uncitable triples -> merge duplicates (incl. A-B / B-A for symmetric INTERACTS_WITH, keep best score)
-> global top-K by score -> keep only chunks cited by a surviving triple, ranked -> pack into the token budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from src.graph.evidence import render_chunk, render_context, render_triple, triple_handle
from src.pipelines.ingest.tokens import TokenBudget, count_tokens, reduction_pct
from src.tools.citation import _sentences

SYMMETRIC = {"INTERACTS_WITH"}


@dataclass
class PruneResult:
    triples: list[dict[str, Any]]
    chunks: list[dict[str, Any]]
    context: str
    tokens_before: int
    tokens_after: int
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def reduction_pct(self) -> float:
        return reduction_pct(self.tokens_before, self.tokens_after)


def dedupe_triples(triples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop uncitable triples and duplicates (same head/relation/tail; symmetric relations ignore direction); best score wins."""
    best: dict[Any, dict[str, Any]] = {}
    for t in triples:
        if not triple_handle(t):
            continue
        k = (frozenset((t["head"], t["tail"])), t["relation"]) if t["relation"] in SYMMETRIC else (t["head"], t["relation"], t["tail"])
        if k not in best or t["score"] > best[k]["score"]:
            best[k] = t
    return sorted(best.values(), key=lambda t: (-t["score"], t["edge_id"]))


def compress_chunk(chunk: dict[str, Any], entity_ids: set[str], sentence_score: Callable[[str, set[str]], float],
                   max_sentences: int, min_score: float = 2.0) -> dict[str, Any]:
    """Sentence-level pruning of one parent chunk: keep the (<= max_sentences) sentences scoring >= min_score, in original order;
    always keep the single best sentence so a cited chunk never becomes empty. Header/section/ids are unchanged."""
    sents = _sentences(chunk["text"])
    if len(sents) <= 1:
        return chunk
    scored = [(sentence_score(x, entity_ids), i) for i, x in enumerate(sents)]
    best = sorted(scored, key=lambda t: (-t[0], t[1]))
    keep = {i for sc, i in best[:max_sentences] if sc >= min_score} or {best[0][1]}
    return {**chunk, "text": " ".join(x for i, x in enumerate(sents) if i in keep), "compressed_from": len(sents)}


def prune_subgraph(sub: dict[str, Any], top_k_edges: int, token_budget: int, max_chunks: int = 4,
                   chunk_score: Callable[[dict[str, Any], float], float] | None = None,
                   sentence_score: Callable[[str, set[str]], float] | None = None, max_sentences: int = 3) -> PruneResult:
    """`chunk_score(chunk, graph_support_share)` -> rank value (higher first); default = graph support only.
    `sentence_score(sentence, entity_ids_of_kept_triples)` enables sentence-level chunk compression."""
    raw_t, raw_c = sub["triples"], sub["chunks"]
    before = count_tokens(render_context(raw_t, raw_c)) if (raw_t or raw_c) else 0
    deduped = dedupe_triples(raw_t)
    triples = deduped[:top_k_edges]
    support = {c["chunk_id"]: 0.0 for c in raw_c}
    for t in triples:  # a chunk is only worth its tokens if a surviving triple cites it
        for cid in t.get("chunk_ids", []):
            if cid in support:
                support[cid] += t["score"]
    top = max(support.values(), default=0.0) or 1.0
    score = chunk_score or (lambda c, share: share)
    chunks = sorted((c for c in raw_c if support[c["chunk_id"]] > 0),
                    key=lambda c: (-score(c, support[c["chunk_id"]] / top), c["chunk_id"]))[:max_chunks]
    if sentence_score is not None:
        ents = {x for t in triples for x in (t["head"], t["tail"])}
        chunks = [compress_chunk(c, ents, sentence_score, max_sentences) for c in chunks]
    budget = TokenBudget(token_budget)
    kept_t, kept_c = budget.pack(triples, render_triple), budget.pack(chunks, render_chunk)
    context = render_context(kept_t, kept_c)
    after = count_tokens(context) if context else 0
    return PruneResult(kept_t, kept_c, context, before, after, {
        "triples_in": len(raw_t), "triples_deduped": len(raw_t) - len(deduped), "triples_kept": len(kept_t),
        "chunks_in": len(raw_c), "chunks_kept": len(kept_c), "budget_used": budget.used})
