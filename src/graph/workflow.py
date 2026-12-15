"""Main cyclic LangGraph StateGraph for the Healthcare Graph RAG.

    START -> red_team_guard -> phi_scrub_input -> sre_precheck -> cache_lookup -> entity_linking -> retrieve -> prune_and_budget
          -> synthesize -> verify --(faithfulness >= 0.95)--> phi_scrub_output -> sre_monitor -> observability -> END
                             `--(< 0.95, retries < 2)--> retrieve   (hops + 1, max 3)      <- the cycle
    early exits to phi_scrub_output: guard refusal, cache hit, circuit open (degraded), no entities, retrieval/LLM failure, retries exhausted

SRE agent (src/agents/sre_agent.py): `sre_precheck` (pre-retrieval: circuit state, max_hops cap, probes) and `sre_monitor`
(post-exec: rolling P95 / 429 rates -> CLOSED/HALF_OPEN/OPEN); `retrieve`/`synthesize` ask it for the current actions
(max-hops cap, fallback model). Observability agent (src/agents/observability_agent.py) is the last node; it never blocks.

    graph = compile_graph(services)
    final = await run_query(services, "Why does fluconazole raise the INR in a patient taking Coumadin?", "HOSP_A")
    dag = export_dag()          # {"mermaid": ..., "nodes": [...], "edges": [...]}  (for the UI visualizer)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.graph.nodes import MAX_HOPS, NODE_DOCS, NODE_NAMES, make_nodes
from src.graph.services import Services
from src.graph.state import GraphState

# (source, router, {label: target})
CONDITIONAL = {
    "red_team_guard": (lambda s: "refuse" if s["guard_verdict"]["action"] == "refuse" else "allow",
                       {"allow": "phi_scrub_input", "refuse": "phi_scrub_output"}),
    "cache_lookup": (lambda s: "hit" if s.get("cache_hit") else ("degraded" if s.get("status") == "degraded" else "miss"),
                     {"miss": "entity_linking", "hit": "phi_scrub_output", "degraded": "phi_scrub_output"}),
    "entity_linking": (lambda s: "seeds" if s.get("seed_entities") else "no_seeds",
                       {"seeds": "retrieve", "no_seeds": "phi_scrub_output"}),
    "retrieve": (lambda s: "error" if s.get("error") else "ok", {"ok": "prune_and_budget", "error": "phi_scrub_output"}),
    "synthesize": (lambda s: "error" if s.get("error") else "ok", {"ok": "verify", "error": "phi_scrub_output"}),
    "verify": (lambda s: "retry" if s.get("status") == "retrying" else "done", {"retry": "retrieve", "done": "phi_scrub_output"}),
}
LINEAR = [("phi_scrub_input", "sre_precheck"), ("sre_precheck", "cache_lookup"), ("prune_and_budget", "synthesize"),
          ("phi_scrub_output", "sre_monitor"), ("sre_monitor", "observability")]
SRE_HOOK_NODES = ("sre_precheck", "retrieve", "synthesize", "sre_monitor")
CYCLE_EDGES = {("verify", "retrieve")}


def build_graph(services: Services | None) -> StateGraph:
    """`services=None` builds the topology only (DAG export); it cannot be run."""
    g = StateGraph(GraphState)
    for name, fn in make_nodes(services).items():
        g.add_node(name, fn)
    g.add_edge(START, "red_team_guard")
    for src, (router, targets) in CONDITIONAL.items():
        g.add_conditional_edges(src, router, targets)
    for a, b in LINEAR:
        g.add_edge(a, b)
    g.add_edge("observability", END)
    return g


def compile_graph(services: Services | None, checkpointer: Any = None) -> CompiledStateGraph:
    return build_graph(services).compile(checkpointer=checkpointer)


compile = compile_graph  # noqa: A001  (spec name)


def initial_state(query: str, tenant_id: str, services: Services, max_hops: int | None = None) -> GraphState:
    hops = max_hops if max_hops is not None else services.settings.max_hops
    if not isinstance(hops, int) or isinstance(hops, bool) or not 1 <= hops <= MAX_HOPS:
        raise ValueError("max_hops must be an integer between 1 and 3")
    return {"query": query, "tenant_id": tenant_id, "hops": hops, "retries": 0, "circuit_state": "closed", "cache_hit": False,
            "error": None, "metrics": {"started_at": time.time()}, "trace": []}


async def run_query(services: Services, query: str, tenant_id: str, max_hops: int | None = None,
                    graph: CompiledStateGraph | None = None) -> GraphState:
    graph = graph or compile_graph(services)
    return await graph.ainvoke(initial_state(query, tenant_id, services, max_hops), {"recursion_limit": 40})


def export_dag(graph: CompiledStateGraph | None = None) -> dict[str, Any]:
    """Mermaid + JSON description of the DAG for the UI visualizer."""
    g = (graph or compile_graph(None)).get_graph()
    nodes = [{"id": n.id, "label": n.id, "kind": "terminal" if n.id in (START, END, "__start__", "__end__") else "node",
              "description": NODE_DOCS.get(n.id, ""), "sre_hook": n.id in SRE_HOOK_NODES} for n in g.nodes.values()]
    edges = [{"source": e.source, "target": e.target, "label": e.data if isinstance(e.data, str) else None, "conditional": bool(e.conditional),
              "cycle": (e.source, e.target) in CYCLE_EDGES} for e in g.edges]
    return {"mermaid": g.draw_mermaid(), "nodes": nodes, "edges": edges, "node_order": list(NODE_NAMES)}


def _cli() -> None:
    from src.graph.demo import build_local_services  # lazy: pulls the index

    ap = argparse.ArgumentParser(description="Run one query through the graph, or export the DAG")
    ap.add_argument("query", nargs="?")
    ap.add_argument("--tenant", default="HOSP_A")
    ap.add_argument("--hops", type=int)
    ap.add_argument("--dag", action="store_true", help="print the Mermaid DAG and exit")
    a = ap.parse_args()
    if a.dag or not a.query:
        print(export_dag()["mermaid"])
        return
    sv = build_local_services()
    st = asyncio.run(run_query(sv, a.query, a.tenant, a.hops))
    print(json.dumps({k: st.get(k) for k in ("status", "answer", "citations", "faithfulness", "hops", "retries", "circuit_state", "trace")},
                     indent=2, default=str))
    print("metrics:", json.dumps({k: v for k, v in st["metrics"].items() if k != "node_ms"}, default=str))


if __name__ == "__main__":
    _cli()
