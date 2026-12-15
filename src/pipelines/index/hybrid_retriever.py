"""Hybrid retrieval: dense seed lookup (+ entity linking) fused with graph centrality via
Reciprocal Rank Fusion, then <=3-hop traversal, edge pruning, and parent-chunk lookup.

Every call is scoped to one tenant; results are re-checked for tenant leakage before return.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from src.config import Settings, get_settings
from src.pipelines.index.embedder import Embedder
from src.pipelines.index.state import IndexState
from src.pipelines.ingest.entity_resolver import EntityResolver, get_default_resolver
from src.pipelines.ingest.models import Chunk
from src.pipelines.ingest.tokens import count_tokens, reduction_pct

plan_log = logging.getLogger("healthcare_rag.query_plan")   # one JSON line per graph traversal (see SeedRetrieval.plan)

HOP_DECAY = 0.7  # edge score multiplier per extra hop


def edge_score(weight: float, hop: int, endpoint_sim: float) -> float:
    """weight x hop decay x (0.5 + best endpoint cosine to the query)."""
    return weight * HOP_DECAY ** (hop - 1) * (0.5 + max(endpoint_sim, 0.0))


class TenantIsolationError(RuntimeError):
    pass


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60, weights: Sequence[float] | None = None) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d)), rank starting at 1.
    Ties break on id so results are deterministic."""
    if k <= 0:
        raise ValueError("rrf_k must be > 0")
    w = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(w) != len(rankings):
        raise ValueError("weights/rankings length mismatch")
    scores: dict[str, float] = {}
    for ranking, wt in zip(rankings, w):
        seen: set[str] = set()
        rank = 0
        for d in ranking:
            if d in seen:
                continue
            seen.add(d)
            rank += 1
            scores[d] = scores.get(d, 0.0) + wt / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass
class ScoredTriple:
    edge_id: str
    head: str
    relation: str
    tail: str
    weight: float
    hop: int
    score: float
    provenance: list[str]
    head_name: str = ""
    tail_name: str = ""
    seeds: list[str] = field(default_factory=list)      # seed entities whose traversal reached this edge
    doc_ids: list[str] = field(default_factory=list)    # documents holding the evidence chunks
    sources: list[str] = field(default_factory=list)    # "[Source: Doc_ID | Edge_ID]" handles

    def text(self) -> str:
        return f"{self.head} {self.relation} {self.tail}"


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


@dataclass
class RetrievalResult:
    tenant_id: str
    query: str
    params: dict[str, Any]
    seeds: list[tuple[str, float]]
    triples: list[ScoredTriple]
    chunks: list[ScoredChunk]
    communities: list[tuple[str, str, float]]  # (id, summary, sim)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def node_ids(self) -> set[str]:
        return {s for s, _ in self.seeds} | {t.head for t in self.triples} | {t.tail for t in self.triples}

    @property
    def chunk_ids(self) -> list[str]:
        return [c.chunk.chunk_id for c in self.chunks]


@dataclass
class SeedRetrieval:
    tenant_id: str
    seeds: list[str]
    missing_seeds: list[str]
    params: dict[str, Any]
    triples: list[ScoredTriple]
    chunks: list[ScoredChunk]
    stats: dict[str, Any]
    plan: dict[str, Any] = field(default_factory=dict)   # query plan: per-seed fan-out by hop + timings (never contains query text)


class HybridRetriever:
    def __init__(self, state: IndexState, embedder: Embedder, resolver: EntityResolver | None = None,
                 settings: Settings | None = None) -> None:
        self.state, self.embedder = state, embedder
        self.resolver = resolver or get_default_resolver()
        self.settings = settings or get_settings()

    # ---- baseline used by eval: plain dense chunk search ----
    def dense_chunks(self, tenant_id: str, query: str, k: int = 10) -> list[tuple[str, float]]:
        q = self.embedder.encode_queries([query])[0]
        return self.state.vectors.search("chunk", tenant_id, q, k)

    def retrieve(
        self, tenant_id: str, query: str, max_hops: int | None = None, top_k_edges: int | None = None,
        rrf_k: int | None = None, seed_k: int = 5, pool: int = 15, top_k_chunks: int = 10,
    ) -> RetrievalResult:
        s = self.settings
        max_hops = max_hops if max_hops is not None else s.max_hops
        top_k_edges = top_k_edges if top_k_edges is not None else s.top_k_edges
        rrf_k = rrf_k if rrf_k is not None else s.rrf_k
        if not tenant_id:
            raise ValueError("tenant_id is required")
        g, vs = self.state.graph, self.state.vectors
        q = self.embedder.encode_queries([query])[0]

        # 1. seed candidates: dense entity search + exact entity linking in the query
        dense = [i for i, _ in vs.search("entity", tenant_id, q, pool)]
        linked = []
        for m in self.resolver.find_entities(query):
            if g.get_node(tenant_id, m.node_id) and m.node_id not in linked:
                linked.append(m.node_id)
        cand = list(dict.fromkeys(dense + linked))
        pr = g.pagerank(tenant_id)
        central = sorted(cand, key=lambda n: (-pr.get(n, 0.0), n))

        # 2. RRF over dense rank, centrality rank (within candidates), and entity-link rank
        rankings = [dense, central] + ([linked] if linked else [])
        fused = rrf_fuse(rankings, rrf_k)
        seeds = fused[:seed_k]

        # 3. k-hop traversal
        sub = g.k_hop(tenant_id, [n for n, _ in seeds], max_hops)

        # 4. score + prune edges
        def sim(nid: str) -> float:
            v = vs.vector("entity", tenant_id, nid)
            return float(v @ q) if v is not None else 0.0

        simcache: dict[str, float] = {}
        def ssim(nid: str) -> float:
            if nid not in simcache:
                simcache[nid] = sim(nid)
            return simcache[nid]

        scored = [
            ScoredTriple(
                h.edge.edge_id, h.edge.head, h.edge.relation, h.edge.tail, h.edge.weight, h.hop,
                edge_score(h.edge.weight, h.hop, max(ssim(h.edge.head), ssim(h.edge.tail))),
                list(h.edge.provenance),
                getattr(g.get_node(tenant_id, h.edge.head), "name", ""), getattr(g.get_node(tenant_id, h.edge.tail), "name", ""),
            )
            for h in sub.edges
        ]
        scored.sort(key=lambda t: (-t.score, t.edge_id))
        kept = scored[:top_k_edges]
        tok_before = count_tokens("\n".join(t.text() for t in scored)) if scored else 0
        tok_after = count_tokens("\n".join(t.text() for t in kept)) if kept else 0

        # 5. parent chunks: evidence from kept edges fused with dense chunk search
        evidence: dict[str, float] = {}
        for t in kept:
            for cid in t.provenance:
                evidence[cid] = evidence.get(cid, 0.0) + t.score
        ev_rank = [c for c, _ in sorted(evidence.items(), key=lambda kv: (-kv[1], kv[0]))]
        dense_chunks = [c for c, _ in vs.search("chunk", tenant_id, q, pool)]
        fused_chunks = rrf_fuse([ev_rank, dense_chunks], rrf_k)[:top_k_chunks]
        tchunks = self.state.chunks.get(tenant_id, {})
        chunks = [ScoredChunk(tchunks[c], sc) for c, sc in fused_chunks if c in tchunks]

        comms = [(cid, self.state.communities[tenant_id][cid].summary, sc)
                 for cid, sc in vs.search("community", tenant_id, q, 2)
                 if cid in self.state.communities.get(tenant_id, {})]

        res = RetrievalResult(
            tenant_id, query, {"max_hops": max_hops, "top_k_edges": top_k_edges, "rrf_k": rrf_k, "seed_k": seed_k},
            seeds, kept, chunks, comms,
            {"candidate_edges": len(scored), "kept_edges": len(kept), "tokens_before": tok_before,
             "tokens_after": tok_after, "token_reduction_pct": reduction_pct(tok_before, tok_after),
             "visited_nodes": len(sub.node_hops)},
        )
        self._assert_isolated(res)
        return res

    def retrieve_from_seeds(
        self, tenant_id: str, seed_entities: Sequence[str], max_hops: int | None = None, top_k_edges: int | None = None,
        query: str = "", max_chunks: int = 4,
    ) -> "SeedRetrieval":
        """Traverse from explicit seeds. Pruning is PER SEED (top_k_edges each), then duplicate edges reached from
        several seeds are merged. Token counts compare the unpruned/duplicated edge lines with the final ones."""
        s = self.settings
        max_hops = max_hops if max_hops is not None else s.max_hops
        top_k_edges = top_k_edges if top_k_edges is not None else s.top_k_edges
        if not tenant_id:
            raise ValueError("tenant_id is required")
        g, vs = self.state.graph, self.state.vectors
        q = self.embedder.encode_queries([query])[0] if query.strip() else None
        tchunks = self.state.chunks.get(tenant_id, {})

        def doc_of(cid: str) -> str | None:
            c = tchunks.get(cid)
            return c.doc_id if c else None

        def to_triple(h, seed: str) -> ScoredTriple:
            e = h.edge
            sim = 0.0
            if q is not None:
                sim = max((float(v @ q) for v in (vs.vector("entity", tenant_id, e.head), vs.vector("entity", tenant_id, e.tail)) if v is not None), default=0.0)
            docs = list(dict.fromkeys(d for d in map(doc_of, e.provenance) if d))
            return ScoredTriple(
                e.edge_id, e.head, e.relation, e.tail, e.weight, h.hop, edge_score(e.weight, h.hop, sim), list(e.provenance),
                getattr(g.get_node(tenant_id, e.head), "name", ""), getattr(g.get_node(tenant_id, e.tail), "name", ""),
                [seed], docs, [f"[Source: {d} | {e.edge_id}]" for d in docs])

        t_start = time.perf_counter()
        resolved, missing = [], []
        for sd in seed_entities:
            nid = sd if g.get_node(tenant_id, sd) else self.resolver.canonical_id(sd)
            (resolved if g.get_node(tenant_id, nid) else missing).append(nid if g.get_node(tenant_id, nid) else sd)
        resolved = list(dict.fromkeys(resolved))

        candidates: list[ScoredTriple] = []   # everything traversed, duplicates across seeds included
        kept: dict[str, ScoredTriple] = {}
        per_seed_plan: list[dict[str, Any]] = []
        for sd in resolved:
            t_seed = time.perf_counter()
            sub = g.k_hop(tenant_id, [sd], max_hops)
            t_trav = time.perf_counter()
            per_seed = sorted((to_triple(h, sd) for h in sub.edges), key=lambda t: (-t.score, t.edge_id))
            candidates += per_seed
            by_depth: dict[str, int] = {}
            for d in sub.node_hops.values():
                by_depth[str(d)] = by_depth.get(str(d), 0) + 1
            edges_by_hop: dict[str, int] = {}
            for h in sub.edges:
                edges_by_hop[str(h.hop)] = edges_by_hop.get(str(h.hop), 0) + 1
            per_seed_plan.append({"seed": sd, "nodes_by_depth": by_depth, "edges_by_hop": edges_by_hop, "edges": len(sub.edges),
                                  "kept": min(len(per_seed), top_k_edges), "traverse_ms": round((t_trav - t_seed) * 1000, 3),
                                  "score_ms": round((time.perf_counter() - t_trav) * 1000, 3)})
            for t in per_seed[:top_k_edges]:
                cur = kept.get(t.edge_id)
                if cur is None:
                    kept[t.edge_id] = t
                else:  # duplicate triple from another seed: merge
                    cur.seeds = sorted(set(cur.seeds) | set(t.seeds))
                    cur.hop, cur.score = min(cur.hop, t.hop), max(cur.score, t.score)
        triples = sorted(kept.values(), key=lambda t: (-t.score, t.edge_id))

        def line(t: ScoredTriple) -> str:
            return t.text() + " " + (t.sources[0] if t.sources else "")
        before = count_tokens("\n".join(line(t) for t in candidates)) if candidates else 0
        after = count_tokens("\n".join(line(t) for t in triples)) if triples else 0

        ev: dict[str, float] = {}
        for t in triples:
            for cid in t.provenance:
                if cid in tchunks:
                    ev[cid] = ev.get(cid, 0.0) + t.score
        ranked = [c for c, _ in sorted(ev.items(), key=lambda kv: (-kv[1], kv[0]))]
        chunks = [ScoredChunk(tchunks[c], ev[c]) for c in ranked[:max_chunks]]
        all_cited = {cid for t in candidates for cid in t.provenance if cid in tchunks}
        baseline = sum(tchunks[c].token_count for c in all_cited)
        incl = sum(c.chunk.token_count for c in chunks)
        plan = {"tenant_id": tenant_id, "seeds": resolved, "missing_seeds": missing, "max_hops": max_hops, "top_k_edges": top_k_edges,
                "per_seed": per_seed_plan, "candidate_edges": len(candidates), "kept_edges": len(triples),
                "chunks_considered": len(ev), "chunks_returned": len(chunks), "dense_rerank": q is not None,
                "total_ms": round((time.perf_counter() - t_start) * 1000, 3)}
        plan_log.info(json.dumps({"event": "query_plan", **plan}))
        res = SeedRetrieval(
            tenant_id, resolved, missing, {"max_hops": max_hops, "top_k_edges": top_k_edges}, triples, chunks,
            {"candidate_edges": len(candidates), "unique_candidate_edges": len({t.edge_id for t in candidates}), "kept_edges": len(triples),
             "tokens_before": before, "tokens_after": after, "token_reduction_pct": reduction_pct(before, after),
             "baseline_chunk_tokens": baseline, "included_chunk_tokens": incl,
             "context_reduction_vs_chunks_pct": reduction_pct(baseline, after + incl)}, plan)
        for c in res.chunks:
            if c.chunk.tenant_id != tenant_id:
                raise TenantIsolationError(f"chunk {c.chunk.chunk_id} not in tenant {tenant_id}")
        for t in res.triples:
            if g.get_edge(tenant_id, t.edge_id) is None:
                raise TenantIsolationError(f"edge {t.edge_id} not in tenant {tenant_id}")
        return res

    def _assert_isolated(self, r: RetrievalResult) -> None:
        t = r.tenant_id
        for c in r.chunks:
            if c.chunk.tenant_id != t:
                raise TenantIsolationError(f"chunk {c.chunk.chunk_id} belongs to {c.chunk.tenant_id}, not {t}")
        for tr in r.triples:
            e = self.state.graph.get_edge(t, tr.edge_id)
            if e is None or e.tenant_id != t:
                raise TenantIsolationError(f"edge {tr.edge_id} not in tenant {t}")
