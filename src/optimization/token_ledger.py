"""Token ledger: exact per-query token reduction vs a naive baseline, cumulative totals, rolling average.

Naive baseline = what a plain RAG would send: the CO-STAR system prompt + question + the full top-N dense chunks
(N = settings.naive_baseline_chunks, default 5) stuffed into the prompt. Optimized = tokens actually sent to the LLM
(system + question + pruned graph context, summed over verify retries); a semantic-cache hit sends 0 prompt tokens.
All counts are tiktoken; percentages are exact (2 dp) and may be negative when a query is cheaper naively.
"""
from __future__ import annotations

import json
import logging
import threading
from collections import deque
from typing import Any

from src.graph.evidence import render_chunk
from src.pipelines.ingest.tokens import count_tokens, reduction_pct

log = logging.getLogger("healthcare_rag.token_ledger")


def naive_context(retriever: Any, tenant_id: str, query: str, top_n: int) -> str:
    chunks = retriever.state.chunks.get(tenant_id, {})
    rows = [chunks[cid] for cid, _ in retriever.dense_chunks(tenant_id, query, top_n) if cid in chunks]
    return "\n".join(render_chunk({"doc_id": c.doc_id, "chunk_id": c.chunk_id, "section": c.section_header, "text": c.text}) for c in rows)


def naive_prompt_tokens(retriever: Any, tenant_id: str, query: str, top_n: int, fixed_tokens: int) -> int:
    """fixed_tokens = system prompt + question template tokens that both pipelines pay."""
    return fixed_tokens + count_tokens(naive_context(retriever, tenant_id, query, top_n))


class TokenLedger:
    def __init__(self, window: int = 100) -> None:
        self._lock = threading.Lock()
        self._recent: deque[dict[str, Any]] = deque(maxlen=window)
        self._tot = {"queries": 0, "baseline_tokens": 0, "optimized_tokens": 0, "cache_hits": 0}
        self._by_tenant: dict[str, dict[str, int]] = {}

    def record(self, tenant_id: str, baseline_tokens: int, optimized_tokens: int, cache_hit: bool = False,
               query_id: str | None = None) -> dict[str, Any]:
        entry = {"event": "token_ledger", "query_id": query_id, "tenant_id": tenant_id, "baseline_tokens": int(baseline_tokens),
                 "optimized_tokens": int(optimized_tokens), "saved_tokens": int(baseline_tokens) - int(optimized_tokens),
                 "reduction_pct": reduction_pct(baseline_tokens, optimized_tokens), "cache_hit": cache_hit}
        with self._lock:
            self._recent.append(entry)
            self._tot["queries"] += 1
            self._tot["baseline_tokens"] += entry["baseline_tokens"]
            self._tot["optimized_tokens"] += entry["optimized_tokens"]
            self._tot["cache_hits"] += int(cache_hit)
            t = self._by_tenant.setdefault(tenant_id, {"queries": 0, "baseline_tokens": 0, "optimized_tokens": 0})
            t["queries"] += 1
            t["baseline_tokens"] += entry["baseline_tokens"]
            t["optimized_tokens"] += entry["optimized_tokens"]
            entry["rolling_avg_pct"] = self._rolling()
            entry["cumulative_reduction_pct"] = reduction_pct(self._tot["baseline_tokens"], self._tot["optimized_tokens"])
        log.info(json.dumps(entry))
        return entry

    def _rolling(self) -> float:
        return round(sum(e["reduction_pct"] for e in self._recent) / len(self._recent), 2) if self._recent else 0.0

    def rolling_avg_pct(self) -> float:
        """Mean of the per-query reduction % over the last `window` queries."""
        with self._lock:
            return self._rolling()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            t = dict(self._tot)
            return {**t, "saved_tokens": t["baseline_tokens"] - t["optimized_tokens"],
                    "cumulative_reduction_pct": reduction_pct(t["baseline_tokens"], t["optimized_tokens"]),
                    "rolling_avg_pct": self._rolling(), "window": self._recent.maxlen, "window_filled": len(self._recent),
                    "by_tenant": {k: {**v, "reduction_pct": reduction_pct(v["baseline_tokens"], v["optimized_tokens"])}
                                  for k, v in self._by_tenant.items()}}
