"""Typed LangGraph state. Nodes return partial updates; `metrics` and `trace` use reducers so nodes can append."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from src.graph.guard import GuardVerdict


def merge_metrics(a: dict[str, Any] | None, b: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(a or {})
    for k, v in (b or {}).items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class GraphState(TypedDict, total=False):
    # --- input (set by the platform) ---
    query: str
    tenant_id: str
    # --- guard / PHI ---
    redacted_query: str
    guard_verdict: GuardVerdict
    # --- retrieval ---
    seed_entities: list[str]
    subgraph: dict[str, Any]          # pruned retriever output: triples + chunks (the citation verifier's context)
    context: str                      # rendered evidence the LLM sees (token-budgeted)
    # --- generation / verification ---
    answer: str
    citations: list[dict[str, Any]]
    faithfulness: float | None
    verification: dict[str, Any]      # raw citation_verifier output of the last pass
    # --- control ---
    hops: int                         # current max_hops (verify loop raises it up to 3)
    retries: int
    circuit_state: str                # closed | half_open | open (owned by the SRE agent)
    sre: dict[str, Any]               # the SRE agent's directive for this request (set by sre_precheck)
    status: str                       # verified | cached | partial | insufficient_evidence | refused | degraded
    error: str | None
    cache_hit: bool
    # --- telemetry ---
    metrics: Annotated[dict[str, Any], merge_metrics]
    trace: Annotated[list[str], operator.add]
