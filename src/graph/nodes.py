"""Node implementations for the Healthcare Graph RAG workflow. `make_nodes(services)` returns {name: async fn(state) -> patch}.

Every node is wrapped by `instrument` (wall-clock per node into metrics.node_ms + the `trace` path).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
import uuid
from typing import Any, Awaitable, Callable

from src.agents.red_team_agent import output_guard, sanitize_subgraph
from src.graph.guard import MESSAGES
from src.graph.llm import INSUFFICIENT, LLMUnavailableError
from src.graph.services import Services
from src.graph.state import GraphState
from src.optimization.pruning import prune_subgraph
from src.optimization.token_ledger import naive_prompt_tokens
from src.pipelines.ingest.tokens import count_tokens, reduction_pct
from src.tools.citation import STOP
from src.prompts.co_star import co_star_chat_prompt
from src.tools import ToolContext, citation_verifier, multi_hop_subgraph_retriever, scrub_phi, tool_context
from src.tools.citation import HANDLE_RE, build_evidence

log = logging.getLogger(__name__)
obs_log = logging.getLogger("healthcare_rag.observability")

MAX_HOPS = 3
CANDIDATE_CHUNKS = 8   # chunks fetched per retrieval and re-ranked by query similarity
NODE_NAMES = ("red_team_guard", "phi_scrub_input", "sre_precheck", "cache_lookup", "entity_linking", "retrieve", "prune_and_budget",
              "synthesize", "verify", "phi_scrub_output", "sre_monitor", "observability")
NODE_DOCS = {
    "red_team_guard": "Pre-retrieval guard: prompt injection, jailbreak, PHI extraction, diagnosis/prescription requests",
    "phi_scrub_input": "Redact PHI from the user query before anything else sees it",
    "sre_precheck": "SRE agent pre-retrieval check: circuit state, max_hops cap (3->1 under load), fallback model, aggressive cache, probes",
    "cache_lookup": "Redis semantic cache (cosine >= cache_threshold, same entities, same tenant)",
    "entity_linking": "Resolve mentions to canonical node ids via mcp-clinical-terminology",
    "retrieve": "multi_hop_subgraph_retriever over the tenant graph at the current max_hops (SRE hook)",
    "prune_and_budget": "Dedupe, global top-K edges, tiktoken token budget",
    "synthesize": "CO-STAR prompt, temperature 0.0, inline citations, fallback-model routing (SRE hook)",
    "verify": "citation_verifier; faithfulness < threshold loops back to retrieve with hops+1",
    "phi_scrub_output": "Redact PHI from the answer, extract citations, populate the semantic cache",
    "sre_monitor": "SRE agent post-exec monitor: rolling P95, LLM/Cosmos 429 rates, circuit transitions, incidents",
    "observability": "Async post-execution telemetry (Observability agent): stage latency, tokens, rolling KPIs -> Cosmos / App Insights / file",
}

_HEADING = re.compile(r"^\s*(#{1,6}\s.*|\*\*[^*]+\*\*:?|[A-Z][A-Za-z /&-]{2,40}:)\s*$")
_REFUSAL = re.compile(r"^\s*(i (can(?:no|')t|am unable|'m unable|won't)|sorry)", re.I)
NO_ENTITY_MSG = (f"{INSUFFICIENT}: no known clinical entity (drug, condition, enzyme or policy) could be identified in the "
                 "question. Please name the drugs, conditions or policies involved.")
DEGRADED_MSG = "The answer service is temporarily degraded; no unverified content is returned. Please retry shortly."


def instrument(name: str, fn: Callable[[GraphState], Awaitable[dict[str, Any]]]):
    async def run(state: GraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        patch = await fn(state)
        ms = round((time.perf_counter() - t0) * 1000, 3)
        return {**patch, "trace": [name], "metrics": {**patch.get("metrics", {}), "node_ms": {name: ms}}}
    run.__name__ = name
    return run


def claims_text(answer: str) -> str:
    """The answer minus headings: only statements are verified."""
    return "\n".join(l for l in answer.splitlines() if l.strip() and not _HEADING.match(l))


def _call_tool(ctx: ToolContext, tool: Any, args: dict[str, Any]) -> Any:
    with tool_context(ctx):  # contextvar set inside the worker thread; the tenant comes from state, never from the LLM
        return tool.invoke(args)


def make_nodes(sv: Services | None) -> dict[str, Callable[[GraphState], Awaitable[dict[str, Any]]]]:
    s = lambda: sv.settings  # noqa: E731  (read per call: PUT /config changes apply to the next request)

    def tool_ctx(state: GraphState, cap: int | None = None) -> ToolContext:
        return ToolContext(tenant_id=state["tenant_id"], retriever=sv.retriever, resolver=sv.resolver, settings=sv.settings,
                           judge=sv.judge, max_hops_cap=cap, top_k_edges=sv.settings.top_k_edges, max_chunks=CANDIDATE_CHUNKS)

    def messages(state: GraphState, context: str):
        hops = min(state.get("metrics", {}).get("hops_applied", state["hops"]), MAX_HOPS)
        prompt = co_star_chat_prompt(state["tenant_id"], hops, top_k_edges=min(s().top_k_edges, 100))
        return prompt.format_messages(question=state["redacted_query"], context=context)

    def prompt_tokens(msgs) -> int:
        return sum(count_tokens(str(m.content)) for m in msgs)

    def naive_baseline(state: GraphState) -> int:
        fixed = prompt_tokens(messages(state, ""))   # system prompt + question: paid by both pipelines
        return naive_prompt_tokens(sv.retriever, state["tenant_id"], state["redacted_query"], s().naive_baseline_chunks, fixed)

    # 1 -------------------------------------------------------------------------------------------
    async def red_team_guard(state: GraphState) -> dict[str, Any]:
        v = await sv.guard.evaluate(state["query"], state["tenant_id"], sv.retriever.state.tenants())   # heuristics + LLM classifier
        if v["action"] == "refuse":
            return {"guard_verdict": v, "status": "refused", "answer": v["message"], "faithfulness": None, "citations": [],
                    "metrics": {"guard_category": v["category"], "guard_rule": v["rule"], "guard_layer": v.get("layer")}}
        return {"guard_verdict": v}

    # 2 -------------------------------------------------------------------------------------------
    async def phi_scrub_input(state: GraphState) -> dict[str, Any]:
        r = scrub_phi(state["query"])
        return {"redacted_query": r.redacted_text, "metrics": {"phi_input_redactions": r.counts}}

    # 2b ------------------------------------------------------------------------------------------
    async def sre_precheck(state: GraphState) -> dict[str, Any]:
        """SRE agent health check before any retrieval: caps max_hops under load and tells later nodes how to behave."""
        admit = getattr(sv.sre, "admit", None)
        if admit is None:   # minimal SREHook implementations only get the per-stage `before` calls
            return {}
        d = admit(dict(state))
        hops = min(state["hops"], d.max_hops_cap) if d.max_hops_cap else state["hops"]
        return {"hops": hops, "circuit_state": d.circuit_state, "sre": d.as_dict(),
                "metrics": {"hops_requested": state["hops"], "sre_mode": d.mode}}

    # 3 -------------------------------------------------------------------------------------------
    async def cache_lookup(state: GraphState) -> dict[str, Any]:
        sre = state.get("sre") or {}
        degraded = {"cache_hit": False, "status": "degraded", "answer": DEGRADED_MSG, "faithfulness": None, "citations": [],
                    "error": "circuit open: serving cached/degraded responses only"}
        if sv.cache is None:
            return degraded if sre.get("serve_degraded") else {"cache_hit": False}
        # aggressive caching under load: accept looser matches (same entities still required)
        thr = max(0.0, sv.cache.threshold - s().sre_aggressive_cache_delta) if sre.get("aggressive_cache") else None
        try:
            ents = sv.resolver.entity_ids_in(state["redacted_query"])
            hit = await asyncio.to_thread(sv.cache.lookup, state["tenant_id"], state["redacted_query"], ents, thr)
        except Exception as exc:  # cache outage must never fail a request
            log.warning("semantic cache lookup failed: %s", exc)
            return {**(degraded if sre.get("serve_degraded") else {"cache_hit": False}), "metrics": {"cache_error": type(exc).__name__}}
        if hit is None:
            return degraded if sre.get("serve_degraded") else {"cache_hit": False}
        p = hit.payload
        base = await asyncio.to_thread(naive_baseline, state)
        return {"cache_hit": True, "answer": p["answer"], "citations": p["citations"], "faithfulness": p["faithfulness"],
                "seed_entities": p["seed_entities"], "subgraph": p.get("subgraph"), "context": p.get("context", ""), "status": "cached",
                "metrics": {"cache_similarity": hit.similarity, "prompt_tokens_baseline": base, "prompt_tokens_sent": 0}}

    # 4 -------------------------------------------------------------------------------------------
    async def entity_linking(state: GraphState) -> dict[str, Any]:
        mentions = sv.resolver.find_entities(state["redacted_query"])  # span detection; canonicalisation below via MCP
        by_surface = list(dict.fromkeys(m.surface for m in mentions))

        mcp_errors: list[str] = []

        async def link(term: str) -> tuple[str | None, bool]:
            try:
                fault = getattr(sv.sre, "mcp_fault", None)   # chaos hook: injected MCP tool timeout
                if fault:
                    await fault("resolve_canonical_entity")
                r = await sv.terminology.resolve(term)
                return ((r.get("entity") or {}).get("node_id") if r.get("resolved") else None), False
            except Exception as exc:  # MCP server down -> local resolver (same data), flagged in metrics
                log.warning("mcp-clinical-terminology failed (%s); using local resolver", type(exc).__name__)   # message may echo the term
                mcp_errors.append("timeout" if isinstance(exc, (TimeoutError, asyncio.TimeoutError)) else type(exc).__name__)
                return sv.resolver.resolve(term).node_id, True
        linked = await asyncio.gather(*(link(t) for t in by_surface))
        seeds = list(dict.fromkeys(n for n, _ in linked if n))
        m = {"seed_count": len(seeds), "terminology_fallback": any(f for _, f in linked)}
        if mcp_errors:
            m["mcp_error"] = mcp_errors[0]
        if not seeds:
            return {"seed_entities": [], "status": "insufficient_evidence", "answer": NO_ENTITY_MSG, "faithfulness": None,
                    "citations": [], "metrics": m}
        return {"seed_entities": seeds, "metrics": m}

    # 5 -------------------------------------------------------------------------------------------
    async def retrieve(state: GraphState) -> dict[str, Any]:
        d = sv.sre.before("retrieve", dict(state))
        hops = min(state["hops"], MAX_HOPS)
        try:
            fault = getattr(sv.sre, "retrieval_fault", None)   # chaos hook: injected latency / Cosmos 429
            if fault:
                await fault()
            out = await asyncio.to_thread(_call_tool, tool_ctx(state, d.max_hops_cap), multi_hop_subgraph_retriever,
                                          {"seed_entities": state["seed_entities"], "max_hops": hops, "query": state["redacted_query"]})
            if not isinstance(out, dict):  # tools return their ToolException message as a string
                raise RuntimeError(f"retriever error: {out}")
        except Exception as exc:
            sv.sre.on_error("retrieve", dict(state), exc)
            return {"error": f"{type(exc).__name__}: {exc}"[:300], "status": "degraded", "answer": DEGRADED_MSG, "faithfulness": None,
                    "citations": [], "circuit_state": d.circuit_state, "metrics": {"retrieve_error": type(exc).__name__}}
        out, san = sanitize_subgraph(out)   # retrieved text is data: strip instruction-like sentences before any model sees it
        return {"subgraph": out, "error": None, "circuit_state": d.circuit_state,
                "metrics": {"hops_applied": out["max_hops_applied"], "missing_seeds": out["missing_seeds"], "query_plan": out.get("plan"),
                            "quarantined_chunks": san["quarantined_chunks"], "quarantined_sentences": san["quarantined_sentences"]}}

    # 6 -------------------------------------------------------------------------------------------
    async def prune_and_budget(state: GraphState) -> dict[str, Any]:
        sub = state["subgraph"]
        qv = await asyncio.to_thread(lambda: sv.embedder.encode_queries([state["redacted_query"]])[0])
        vecs = sv.retriever.state.vectors

        def chunk_score(c: dict[str, Any], support_share: float) -> float:   # evidence support (graph) + query similarity (dense)
            v = vecs.vector("chunk", state["tenant_id"], c["chunk_id"])
            return 0.5 * support_share + 0.5 * (float(v @ qv) if v is not None else 0.0)
        q_ents = set(sv.resolver.entity_ids_in(state["redacted_query"]))
        q_toks = {w for w in re.findall(r"[a-z0-9][a-z0-9.-]+", state["redacted_query"].lower()) if len(w) > 3 and w not in STOP}

        def sentence_score(sent: str, ents: set[str]) -> float:   # entity mentions dominate; query-term overlap breaks ties
            mentioned = set(sv.resolver.entity_ids_in(sent))
            return 2.0 * len(mentioned & (ents | q_ents)) + len(q_toks & set(re.findall(r"[a-z0-9][a-z0-9.-]+", sent.lower())))
        res = prune_subgraph(sub, s().top_k_edges, s().context_token_budget, s().max_context_chunks, chunk_score,
                             sentence_score if s().compress_chunks else None, s().max_sentences_per_chunk)
        base = await asyncio.to_thread(naive_baseline, state)
        sent = prompt_tokens(messages(state, res.context))
        return {"subgraph": {**sub, "triples": res.triples, "chunks": res.chunks}, "context": res.context,
                "metrics": {"edges_candidate": sub["stats"]["candidate_edges"], "edges_kept": len(res.triples), "chunks_kept": len(res.chunks),
                            "triples_deduped": res.stats["triples_deduped"], "tokens_before": res.tokens_before, "tokens_after": res.tokens_after,
                            "prune_reduction_pct": res.reduction_pct, "prompt_tokens_baseline": base,
                            "tokens_baseline": base, "tokens_context": sent, "token_reduction_pct": reduction_pct(base, sent)}}

    # 7 -------------------------------------------------------------------------------------------
    async def synthesize(state: GraphState) -> dict[str, Any]:
        d = sv.sre.before("synthesize", dict(state))
        if not state.get("context"):  # nothing retrieved: do not ask a model to improvise
            return {"answer": f"{INSUFFICIENT}: no verified triples or source chunks were found for these entities.",
                    "circuit_state": d.circuit_state, "metrics": {"model": "none"}}
        msgs = messages(state, state["context"])
        try:
            r = await sv.llm.ainvoke(msgs, prefer_fallback=d.prefer_fallback_model, fault=getattr(sv.sre, "llm_fault", None))
        except LLMUnavailableError as exc:
            sv.sre.on_error("synthesize", dict(state), exc)
            return {"error": str(exc)[:300], "status": "degraded", "answer": DEGRADED_MSG, "faithfulness": None, "citations": [],
                    "circuit_state": d.circuit_state, "metrics": {"llm_error": "LLMUnavailableError"}}
        sent = state["metrics"].get("prompt_tokens_sent", 0) + prompt_tokens(msgs)   # every verify retry re-sends the prompt
        return {"answer": r.text, "circuit_state": d.circuit_state,
                "metrics": {"prompt_tokens_sent": sent, "model": r.model, "fallback_used": r.fallback_used, "primary_error": r.primary_error}}

    # 8 -------------------------------------------------------------------------------------------
    async def verify(state: GraphState) -> dict[str, Any]:
        answer = state["answer"]
        retries, hops = state["retries"], state["hops"]
        if _REFUSAL.match(answer):  # the model itself refused (diagnosis/prescription): nothing to verify
            return {"status": "refused", "faithfulness": None, "citations": []}
        insufficient = answer.startswith(INSUFFICIENT)
        ver: dict[str, Any] = {}
        if insufficient:
            faith = 0.0
        else:
            res = await asyncio.to_thread(_call_tool, tool_ctx(state), citation_verifier,
                                          {"claim": claims_text(answer), "subgraph_context": state["subgraph"], "require_citations": True})
            ver = res if isinstance(res, dict) else {"verdict": "error", "score": 0.0, "claims": [], "error": str(res)}
            faith = float(ver["score"])
        m = {"faithfulness_by_pass": {str(retries): faith}}
        if faith >= s().faithfulness_threshold:
            return {"faithfulness": faith, "verification": ver, "status": "verified", "metrics": m}
        cap = (state.get("sre") or {}).get("max_hops_cap")
        if retries < s().max_retries and not (cap and hops >= cap):  # cycle: widen the traversal (pointless while SRE caps it)
            return {"faithfulness": faith, "verification": ver, "status": "retrying", "hops": min(hops + 1, MAX_HOPS),
                    "retries": retries + 1, "metrics": m}
        if insufficient:
            return {"faithfulness": faith, "verification": ver, "status": "insufficient_evidence", "metrics": m}
        ok = [c for c in ver.get("claims", []) if c["status"] == "supported"]
        if not ok:
            return {"faithfulness": faith, "verification": ver, "status": "insufficient_evidence",
                    "answer": f"{INSUFFICIENT}: none of the generated statements could be verified against the retrieved evidence.",
                    "metrics": {**m, "partial_dropped_claims": len(ver.get("claims", []))}}
        body = "\n".join(f"- {c['claim'].lstrip('-* ')} {' '.join(c['cited_handles'])}".rstrip() for c in ok)
        dropped = len(ver["claims"]) - len(ok)
        return {"faithfulness": faith, "verification": ver, "status": "partial",
                "answer": f"Partial answer: {dropped} of {len(ver['claims'])} statements could not be verified against the knowledge graph "
                          f"and were withheld.\n{body}", "metrics": {**m, "partial_dropped_claims": dropped}}

    # 9 -------------------------------------------------------------------------------------------
    async def phi_scrub_output(state: GraphState) -> dict[str, Any]:
        r = scrub_phi(state.get("answer", ""))
        out: dict[str, Any] = {"answer": r.redacted_text, "metrics": {"phi_output_redactions": r.counts}}
        leak = output_guard(r.redacted_text)   # canary tokens / system-prompt text must never leave the service
        if leak:
            log.warning("output guard blocked a response: %s", leak["reason"])
            return {"answer": MESSAGES["output_leak"], "status": "refused", "faithfulness": None, "citations": [],
                    "guard_verdict": {"action": "refuse", "category": "output_leak", "rule": leak["rule"], "message": MESSAGES["output_leak"],
                                      "layer": "output"}, "metrics": {"output_guard": leak["reason"]}}
        if state.get("cache_hit") or state.get("status") in ("refused", "degraded") or not state.get("subgraph"):
            return out
        valid = build_evidence(state["subgraph"], sv.resolver).handles
        cites = [{"handle": f"[Source: {d.strip()} | {i.strip()}]", "doc_id": d.strip(), "id": i.strip(),
                  "valid": (d.strip(), i.strip()) in valid} for d, i in dict.fromkeys(HANDLE_RE.findall(r.redacted_text))]
        out["citations"] = cites
        if state.get("status") == "verified" and sv.cache is not None:
            payload = {"answer": r.redacted_text, "citations": cites, "faithfulness": state.get("faithfulness"),
                       "seed_entities": state.get("seed_entities", []), "subgraph": state.get("subgraph"), "context": state.get("context", "")}
            try:
                aggressive = (state.get("sre") or {}).get("aggressive_cache")
                await asyncio.to_thread(sv.cache.store, state["tenant_id"], state["redacted_query"], payload,
                                        sv.resolver.entity_ids_in(state["redacted_query"]),
                                        int(sv.cache.ttl_s * s().sre_aggressive_cache_ttl_x) if aggressive else None)
            except Exception as exc:
                log.warning("semantic cache store failed: %s", exc)
        return out

    # 10 ------------------------------------------------------------------------------------------
    async def sre_monitor(state: GraphState) -> dict[str, Any]:
        """SRE agent post-execution monitor: feeds this request's outcome to the circuit breaker."""
        observe = getattr(sv.sre, "observe", None)
        if observe is None:
            return {}
        try:
            return await observe(dict(state))
        except Exception as exc:  # the monitor must never break a user request
            log.warning("sre monitor failed: %s", exc)
            return {}

    # 11 ------------------------------------------------------------------------------------------
    async def observability(state: GraphState) -> dict[str, Any]:
        try:   # Observability agent: builds the trace in O(1), writes it on a background thread
            return await sv.observability.node(dict(state), sv)
        except Exception as exc:  # telemetry must never break a user request
            log.warning("observability failed: %s", exc)
            return {}

    fns = dict(red_team_guard=red_team_guard, phi_scrub_input=phi_scrub_input, sre_precheck=sre_precheck, cache_lookup=cache_lookup,
               entity_linking=entity_linking, retrieve=retrieve, prune_and_budget=prune_and_budget, synthesize=synthesize, verify=verify,
               phi_scrub_output=phi_scrub_output, sre_monitor=sre_monitor, observability=observability)
    return {n: instrument(n, fns[n]) for n in NODE_NAMES}
