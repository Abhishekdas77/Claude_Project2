"""RCA agent: an event-driven diagnostic LangGraph subgraph that turns an SRE alert into a markdown root-cause report.

    SRE alert (circuit OPEN / recovered) --> RCAAgent.on_alert --> subgraph:

      collect      failed requests, latency spikes, low-faithfulness events, incidents, latency stats   (mcp-telemetry-store)
        -> correlate   timeline, impact, stage attribution, MCP tool timeouts, graph query plans (retriever.plan, stored in the trace)
        -> hypothesize ranked hypotheses, each with the trace IDs that support it
        -> write       LLM at temperature 0 writes the report; validated, deterministic template if the LLM is unavailable/invalid
        -> save        docs/rca/RCA_<UTC timestamp>_<id>.md  +  mirror to docs/RCA_report.md  (served by GET /rca/latest)

Evidence comes from the telemetry store only through `TelemetryReader`: `MCPTelemetryReader` calls the real mcp-telemetry-store
tools (get_recent_traces / query_metrics / list_incidents); `RepoReader` reads the same repository in-process (API default).
Traces never contain query text or PHI (see observability_agent), and the finished report is scrubbed once more.

The LLM only *writes*: every fact, number and trace ID comes from the structured analysis, and the output is rejected (and the
template used) if a section is missing or it cites a trace ID that is not in the evidence.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import os
import re
import statistics
import threading
import time
from pathlib import Path
from typing import Any, Callable, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config import Settings

log = logging.getLogger("healthcare_rag.rca")
ROOT = Path(__file__).resolve().parents[2]
TRACE_ID_RE = re.compile(r"\b[0-9a-f]{32}\b")
SECTIONS = ("Timeline", "Impact", "Root cause", "Evidence", "Contributing factors", "Remediation", "Prevention")
COSMOS_RE = re.compile(r"429|requestratetoolarge|request rate is large|throttl|RU/s", re.I)
LLM_429_RE = re.compile(r"llm|primary and fallback|rate.?limit|too many requests", re.I)
MAX_IDS = 5


def _iso(t: float | dt.datetime) -> str:
    d = t if isinstance(t, dt.datetime) else dt.datetime.fromtimestamp(t, dt.timezone.utc)
    return d.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else ROOT / q


def _payload(out: Any) -> dict[str, Any]:
    if isinstance(out, list):
        out = "".join(b["text"] if isinstance(b, dict) else str(b) for b in out)
    return json.loads(out) if isinstance(out, str) else out


# ------------------------------------------------------------------ telemetry readers
class TelemetryReader(Protocol):
    source: str

    async def traces(self, tenant_id: str, n: int) -> list[dict[str, Any]]: ...
    async def latency_stats(self, tenant_id: str, window: str) -> dict[str, Any] | None: ...
    async def incidents(self, tenant_id: str, since: str, limit: int) -> list[dict[str, Any]]: ...


class MCPTelemetryReader:
    """Reads through the mcp-telemetry-store MCP server (LangChain MCP client)."""
    source = "mcp-telemetry-store (MCP)"

    def __init__(self, toolbox: Any) -> None:
        self.box = toolbox

    async def _call(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool not in self.box._tools:
            await self.box.get_tools(["telemetry_store"])
        return _payload(await self.box.tool(tool).ainvoke(args))

    async def traces(self, tenant_id: str, n: int) -> list[dict[str, Any]]:
        return (await self._call("get_recent_traces", {"tenant_id": tenant_id, "n": n}))["traces"]

    async def latency_stats(self, tenant_id: str, window: str) -> dict[str, Any] | None:
        return (await self._call("query_metrics", {"tenant_id": tenant_id, "metric": "latency_ms", "window": window}))["stats"]

    async def incidents(self, tenant_id: str, since: str, limit: int) -> list[dict[str, Any]]:
        return (await self._call("list_incidents", {"tenant_id": tenant_id, "since": since, "limit": limit}))["incidents"]


class RepoReader:
    """Same tools, called in-process on the TelemetryRepo the MCP server wraps."""
    source = "mcp-telemetry-store repository (in-process)"

    def __init__(self, repo_getter: Callable[[], Any]) -> None:
        self._repo = repo_getter

    def _r(self) -> Any:
        r = self._repo()
        if r is None:
            raise RuntimeError("telemetry repository is not configured")
        return r

    async def traces(self, tenant_id: str, n: int) -> list[dict[str, Any]]:
        return (await asyncio.to_thread(self._r().recent_traces, tenant_id, n))["traces"]

    async def latency_stats(self, tenant_id: str, window: str) -> dict[str, Any] | None:
        return (await asyncio.to_thread(self._r().query_metrics, tenant_id, "latency_ms", window))["stats"]

    async def incidents(self, tenant_id: str, since: str, limit: int) -> list[dict[str, Any]]:
        return (await asyncio.to_thread(self._r().list_incidents, tenant_id, None, since, limit))["incidents"]


# ------------------------------------------------------------------ analysis (pure functions: easy to test)
def _stage_means(rows: list[dict[str, Any]]) -> dict[str, float]:
    keys = {k for r in rows for k in (r.get("stage_ms") or {})}
    return {k: round(statistics.fmean(float((r.get("stage_ms") or {}).get(k, 0.0)) for r in rows), 2) for k in sorted(keys)} if rows else {}


def classify(traces: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    """Split traces into failed / latency-spike / low-faithfulness and compute the spike threshold."""
    pipeline = [t for t in traces if not t.get("cache_hit") and t.get("status") != "refused" and t.get("latency_ms") is not None]
    lats = sorted(t["latency_ms"] for t in pipeline)
    med = statistics.median(lats) if lats else 0.0
    ok = sorted(t["latency_ms"] for t in pipeline if t.get("status") != "degraded" and not t.get("error"))   # fast failures would drag it down
    typical = ok[len(ok) // 4] if ok else 0.0   # fast quartile of the healthy requests: still "normal" when most of the window is slow
    thr = min(settings.sre_p95_warn_ms, max(8 * typical, 200.0))   # never above the SRE warn threshold
    breaker = [t for t in traces if str(t.get("error") or "").startswith("circuit open")]   # refused by design: a consequence, not a cause
    failed = [t for t in traces if (t.get("status") == "degraded" or t.get("error")) and t not in breaker]
    spikes = [t for t in pipeline if t["latency_ms"] >= thr]
    low = [t for t in traces if t.get("faithfulness") is not None and t["faithfulness"] < settings.faithfulness_threshold]
    fallbacks = [t for t in traces if t.get("fallback_used") or t.get("mcp_fallback")]   # answered, but only thanks to a fallback path
    ids = {id(t) for t in failed} | {id(t) for t in spikes} | {id(t) for t in low} | {id(t) for t in fallbacks}
    return {"failed": failed, "spikes": spikes, "low_faith": low, "breaker": breaker, "fallbacks": fallbacks, "affected": [t for t in traces if id(t) in ids],
            "spike_threshold_ms": round(thr, 1), "median_ms": round(med, 1)}


def _ids(rows: list[dict[str, Any]], n: int = MAX_IDS) -> list[str]:
    return [r["trace_id"] for r in sorted(rows, key=lambda r: r.get("ts", ""))[:n] if r.get("trace_id")]


def hypothesize(traces: list[dict[str, Any]], cls: dict[str, Any], mcp_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank candidate root causes by (share of affected requests they explain) x (how specific the signal is)."""
    affected, spikes = cls["affected"], cls["spikes"]
    if not affected:
        return []
    base = [t for t in traces if t not in affected and not t.get("cache_hit") and t.get("stage_ms")]
    base_stage, spike_stage = _stage_means(base), _stage_means(spikes)
    out: list[dict[str, Any]] = []

    def add(hid, title, category, weight, rows, facts, remediation, prevention, why):
        if not rows:
            return
        cov = len({id(r) for r in rows} & {id(a) for a in affected}) / len(affected)
        out.append({"id": hid, "title": title, "category": category, "score": round(min(1.0, cov) * weight, 2), "coverage": round(cov, 2),
                    "affected_requests": len(rows), "trace_ids": _ids(rows), "facts": facts, "remediation": remediation,
                    "prevention": prevention, "why": why})

    cosmos = [t for t in cls["failed"] if COSMOS_RE.search(str(t.get("error") or "")) and "llm" not in str(t.get("error") or "").lower()
              and "primary and fallback" not in str(t.get("error") or "")]
    add("H-COSMOS", "Cosmos DB throttling (HTTP 429 / RU/s exhausted) during graph retrieval", "datastore_throttling", 1.0, cosmos,
        [f"{len(cosmos)} request(s) failed in the retrieve stage with an HTTP 429 / RequestRateTooLarge error",
         f"first at {min(t['ts'] for t in cosmos) if cosmos else '-'}"],
        ["Raise Cosmos RU/s (or enable autoscale) on the graph containers for the affected tenants",
         "Keep the SRE circuit breaker engaged until retrieval errors stop; serve cached answers meanwhile",
         "Check hot partitions: one tenant's burst should not exhaust shared RU/s"],
        ["Alert on Cosmos 429 rate and normalized RU consumption > 70% before the breaker has to open",
         "Load-test at target concurrency (k6) with RU headroom checks; add client-side retry-after backoff"],
        "retrieval requests failed with Cosmos-style 429 errors")

    llm_rows = [t for t in traces if t.get("fallback_used")] + [t for t in cls["failed"] if "primary and fallback" in str(t.get("error") or "")
                                                                or (LLM_429_RE.search(str(t.get("error") or "")) and "synthesize" in (t.get("path") or []))]
    llm_rows = list({id(t): t for t in llm_rows}.values())
    hard = [t for t in llm_rows if t.get("status") == "degraded"]
    add("H-LLM429", "LLM provider rate limiting (HTTP 429) on the primary model" + (" and the fallback" if hard else ""), "llm_rate_limit",
        0.9, llm_rows,
        [f"{len(llm_rows)} request(s) hit a 429 from the primary model; {len(llm_rows) - len(hard)} were saved by the fallback model, "
         f"{len(hard)} ended degraded because the fallback failed too"],
        ["Raise the deployment's TPM/RPM quota or add a second deployment/region behind the router",
         "Keep SRE fallback routing on (prefer_fallback) until the primary's 429 rate drops below the warn threshold"],
        ["Token-bucket the LLM client (respect Retry-After); budget tokens per tenant",
         "Increase semantic-cache hit rate (fewer LLM calls) and keep the token-reduction KPI >= 40%"],
        "synthesis requests were rejected with 429 by the LLM provider")

    if spikes and spike_stage:
        deltas = {k: spike_stage.get(k, 0.0) - base_stage.get(k, 0.0) for k in spike_stage}
        dom, delta = max(deltas.items(), key=lambda kv: kv[1])
        plans = [(t, t["query_plan"]) for t in spikes if t.get("query_plan")]
        facts = [f"{len(spikes)} request(s) at or above the {cls['spike_threshold_ms']} ms spike threshold (median {cls['median_ms']} ms)",
                 f"dominant stage: {dom} averaged {spike_stage.get(dom)} ms in spikes vs {base_stage.get(dom, 0.0)} ms in normal requests "
                 f"(+{delta:.0f} ms)"]
        title, cat = f"Latency spike concentrated in the {dom.removesuffix('_ms')} stage", "latency"
        rem = ["Inspect the stage's dependency health and recent deploys / config changes", "Let the SRE breaker keep max_hops at 1 while it lasts"]
        prev = ["Alert on per-stage P95, not only end-to-end latency"]
        if dom == "graph_traversal_ms" and plans:
            trav = statistics.fmean(p["total_ms"] for _, p in plans)
            stage = spike_stage["graph_traversal_ms"]
            fan = statistics.fmean(p["candidate_edges"] for _, p in plans)
            base_fan = [t["query_plan"]["candidate_edges"] for t in base if t.get("query_plan")]
            facts.append(f"query plans: in-process traversal took {trav:.1f} ms of the {stage:.0f} ms stage "
                         f"({100 * trav / max(stage, 1e-9):.0f}%); mean fan-out {fan:.0f} candidate edges"
                         + (f" vs {statistics.fmean(base_fan):.0f} normally" if base_fan else ""))
            if trav < 0.3 * stage:
                title, cat = "Latency spike outside the graph traversal itself (datastore / network / injected delay)", "infra_latency"
                facts.append("the traversal compute is a small share of the stage, so the delay is waiting on the store or network, not an expensive plan")
                rem = ["Check Cosmos / network latency and throttling metrics for the retrieval path", *rem]
                prev = ["Add dependency-latency SLOs for the graph store", *prev]
            elif base_fan and fan >= 2 * statistics.fmean(base_fan):
                title, cat = "Latency spike from expensive query plans (hop fan-out)", "query_plan"
                rem = ["Lower max_hops / top_k_edges for these seeds; add a max-neighbors cap in k_hop", *rem]
                prev = ["Cap fan-out per hop and alert on plan cost (candidate_edges) outliers", *prev]
        elif dom == "llm_synthesis_ms":
            title, cat = "Latency spike in LLM synthesis", "llm_latency"
            rem = ["Check provider latency/status; route to the faster fallback model", *rem]
        add("H-LATENCY", title, cat, 0.9 if cat != "latency" else 0.7, spikes, facts, rem, prev, "a stage's latency exceeded its normal range")

    mcp = [t for t in traces if t.get("mcp_fallback")]
    ev = [e for e in mcp_events if e.get("kind") == "timeout"]
    add("H-MCP", "mcp-clinical-terminology tool timeouts forced the local-resolver fallback", "mcp_timeout", 0.6, mcp,
        [f"{len(mcp)} request(s) fell back to the local resolver after the MCP call failed ({', '.join(sorted({str(t.get('mcp_error')) for t in mcp}))})"]
        + ([f"{len(ev)} MCP tool timeout event(s) recorded by the client interceptor (tools: {', '.join(sorted({e['tool'] for e in ev}))})"] if ev else []),
        ["Check the MCP server process / endpoint health and its timeout (MCP_TIMEOUT_S) and retry settings",
         "The local-resolver fallback keeps answers correct, so this is a latency/availability risk, not a data risk"],
        ["Run the MCP servers with health probes and autoscaling; alert on mcp_fallback rate"], "entity linking via MCP failed")

    low = cls["low_faith"]
    capped = [t for t in low if t.get("hops") is not None and t.get("hops_requested") and t["hops"] < t["hops_requested"]]
    add("H-HOPCAP", "SRE hop reduction (max_hops 3->1) lowered evidence coverage and faithfulness", "degraded_mode_tradeoff", 0.8, capped,
        [f"{len(capped)} low-faithfulness request(s) ran with fewer hops than requested (SRE throttling)"],
        ["Fix the underlying load problem so the breaker can restore full traversal", "Re-run affected questions at full hops after recovery"],
        ["Tune throttle thresholds so hops are capped only when needed; cache verified answers for common multi-hop questions"],
        "traversal was capped, so multi-hop evidence was missing")
    gap = [t for t in low if t not in capped and (t.get("context_recall") or 1.0) < 1.0]
    add("H-RECALL", "Retrieval did not cover all question entities (low context recall)", "retrieval_gap", 0.6, gap,
        [f"{len(gap)} low-faithfulness request(s) with context_recall < 1"],
        ["Check entity linking and graph coverage for the missing seeds"], ["Extend the golden set / Recall@K monitoring to these questions"],
        "evidence for some entities was absent")

    out.sort(key=lambda h: (-h["score"], h["id"]))
    for i, h in enumerate(out, 1):
        h["rank"] = i
    return out


def analyse(traces: list[dict[str, Any]], incidents: list[dict[str, Any]], settings: Settings, mcp_events: list[dict[str, Any]],
            trigger: dict[str, Any], latency_stats: dict[str, Any] | None = None) -> dict[str, Any]:
    cls = classify(traces, settings)
    hyps = hypothesize(traces, cls, mcp_events)
    pipeline = [t for t in traces if not t.get("cache_hit") and t.get("latency_ms") is not None]
    lats = sorted(t["latency_ms"] for t in pipeline)
    p95 = lats[min(len(lats) - 1, int(0.95 * len(lats)))] if lats else None
    timeline: list[dict[str, Any]] = []
    for label, rows in (("first failed request", cls["failed"]), ("first latency spike", cls["spikes"]), ("first low-faithfulness answer", cls["low_faith"]),
                        ("first MCP fallback", [t for t in traces if t.get("mcp_fallback")]), ("first request served with SRE-capped hops",
                                                                                         [t for t in traces if t.get("hops") and t.get("hops_requested") and t["hops"] < t["hops_requested"]])):
        if rows:
            r = min(rows, key=lambda t: t["ts"])
            timeline.append({"ts": r["ts"], "event": label, "trace_id": r["trace_id"],
                             "detail": f"status={r.get('status')} latency={r.get('latency_ms')} ms circuit={r.get('circuit_state')}"})
    for i in incidents:
        timeline.append({"ts": i["ts"], "event": f"SRE incident [{i['severity']}]: {i['title']}", "trace_id": None, "detail": (i.get("description") or "").split(". window=")[0][:200]})
    a = trigger.get("alert") or {}
    if a.get("ts"):
        timeline.append({"ts": _iso(a["ts"]), "event": f"RCA triggered by alert: {a.get('title')}", "trace_id": None, "detail": ""})
    timeline.sort(key=lambda e: e["ts"])
    states = [t.get("circuit_state") for t in sorted(traces, key=lambda t: t["ts"])]
    return {
        "trigger": {"title": a.get("title"), "severity": a.get("severity"), "state": a.get("state"), "reasons": a.get("reasons", []),
                    "description": a.get("description")},
        "classification": {k: len(cls[k]) for k in ("failed", "spikes", "low_faith", "affected", "breaker")} | {
            "spike_threshold_ms": cls["spike_threshold_ms"], "median_ms": cls["median_ms"]},
        "impact": {"requests_in_window": len(traces), "pipeline_requests": len(pipeline), "affected": len(cls["affected"]),
                   "failed": len(cls["failed"]), "served_degraded_by_circuit": len(cls["breaker"]),
                   "degraded_pct": round(100 * (len(cls["failed"]) + len(cls["breaker"])) / max(len(traces), 1), 1),
                   "latency_p95_ms": p95, "latency_max_ms": lats[-1] if lats else None, "latency_median_ms": cls["median_ms"],
                   "metric_latency_stats": latency_stats, "circuit_states_seen": sorted({s for s in states if s}),
                   "low_faithfulness": len(cls["low_faith"])},
        "stage_means_ms": {"normal": _stage_means([t for t in pipeline if t not in cls["affected"]]), "spike": _stage_means(cls["spikes"])},
        "mcp_events": mcp_events[-10:], "timeline": timeline, "hypotheses": hyps,
        "evidence_trace_ids": sorted({i for h in hyps for i in h["trace_ids"]} | {e["trace_id"] for e in timeline if e["trace_id"]}),
        "incidents": [{k: i.get(k) for k in ("id", "ts", "severity", "title")} for i in incidents],
    }


# ------------------------------------------------------------------ report writing
def render_template(a: dict[str, Any], meta: dict[str, Any]) -> str:
    h = a["hypotheses"]
    top = h[0] if h else None
    imp = a["impact"]
    L = [f"# RCA: {top['title'] if top else 'No anomaly found in the evidence window'}", "",
         f"- **Report ID:** {meta['report_id']}", f"- **Generated (UTC):** {meta['generated']}",
         f"- **Trigger:** {a['trigger']['title']} ({a['trigger']['severity']})", f"- **Tenants:** {', '.join(meta['tenants'])}",
         f"- **Evidence window:** last {meta['lookback_s']} s before the trigger; source: {meta['source']}",
         f"- **Report writer:** {meta['writer']}"]
    if meta.get("chaos"):
        L += ["", f"> **Fault injection was used during this evidence window** (SRE chaos hook; UTC: {meta['chaos']}). The incident is a drill "
              "produced on purpose, not a production outage."]
    L += ["", "## Summary", "",
          (f"{imp['affected']} of {imp['requests_in_window']} requests in the window were affected "
           f"({imp['failed']} failed, {a['classification']['spikes']} latency spikes, {imp['low_faithfulness']} low-faithfulness; "
           f"a further {imp['served_degraded_by_circuit']} were answered in degraded mode by the open circuit breaker). "
           + (f"Most likely cause: **{top['title']}** (score {top['score']})." if top else "No failed, slow or unfaithful requests were found."))]
    L += ["", "## Timeline (UTC)", "", "| Time | Event | Trace | Detail |", "|---|---|---|---|"]
    L += [f"| {e['ts']} | {e['event']} | {e['trace_id'] or ''} | {e['detail']} |" for e in a["timeline"]] or ["| - | no events | | |"]
    L += ["", "## Impact", "",
          f"- Requests in window: {imp['requests_in_window']} (pipeline requests: {imp['pipeline_requests']})",
          f"- Failed requests: {imp['failed']}; refused by the open circuit (degraded notice, by design): {imp['served_degraded_by_circuit']}; "
          f"total degraded {imp['degraded_pct']}% of requests",
          f"- Latency: median {imp['latency_median_ms']} ms, P95 {imp['latency_p95_ms']} ms, max {imp['latency_max_ms']} ms (spike threshold {a['classification']['spike_threshold_ms']} ms)",
          f"- Low-faithfulness answers: {imp['low_faithfulness']}",
          f"- Circuit states observed on requests: {', '.join(imp['circuit_states_seen']) or 'n/a'}",
          "- Patient-safety note: degraded responses carry no unverified clinical content; answers are either verified, cached-verified, or an explicit degraded notice."]
    L += ["", "## Root cause", ""]
    if top:
        L += [f"**{top['title']}** - {top['why']}.", ""] + [f"- {f}" for f in top["facts"]]
    else:
        L += ["No root cause could be established from the available telemetry."]
    L += ["", "### Ranked hypotheses", "", "| Rank | Hypothesis | Score | Requests | Example traces |", "|---|---|---|---|---|"]
    L += [f"| {x['rank']} | {x['title']} | {x['score']} | {x['affected_requests']} | {', '.join(x['trace_ids'][:2])} |" for x in h] or ["| - | - | - | - | - |"]
    L += ["", "## Evidence (trace IDs)", ""]
    for x in h:
        L += [f"**{x['rank']}. {x['title']}**", ""] + [f"- {f}" for f in x["facts"]] + [f"- Trace IDs: {', '.join(x['trace_ids'])}", ""]
    if a["stage_means_ms"]["spike"]:
        L += ["Mean stage latency (ms), normal vs spike requests:", "", "| Stage | Normal | Spike |", "|---|---|---|"]
        L += [f"| {k} | {a['stage_means_ms']['normal'].get(k, 0)} | {v} |" for k, v in a["stage_means_ms"]["spike"].items()] + [""]
    if a["mcp_events"]:
        L += ["MCP client events: " + "; ".join(f"{e['tool']} {e['kind']}" for e in a["mcp_events"][-5:]), ""]
    if a["incidents"]:
        L += ["SRE incidents: " + "; ".join(f"{i['id']} [{i['severity']}] {i['title']}" for i in a["incidents"][:6]), ""]
    L += ["## Contributing factors", ""]
    rest = h[1:]
    L += [f"- {x['title']} (score {x['score']}; traces {', '.join(x['trace_ids'][:2])})" for x in rest] or ["- None identified beyond the root cause."]
    L += ["", "## Remediation steps", ""]
    steps = list(dict.fromkeys(s for x in h[:3] for s in x["remediation"]))
    L += [f"{i}. {s}" for i, s in enumerate(steps or ["No action required."], 1)]
    L += ["", "## Prevention actions", ""]
    prev = list(dict.fromkeys(s for x in h[:3] for s in x["prevention"]))
    L += [f"- {s}" for s in prev or ["Keep the telemetry and SRE alerting in place."]]
    return "\n".join(L) + "\n"


SYSTEM = ("You are the SRE incident analyst for a healthcare knowledge-graph RAG platform. Write a markdown RCA report from the JSON analysis you "
          "are given. Use ONLY facts, numbers and 32-hex trace IDs present in the JSON; never invent any. No PHI. Use exactly these level-2 "
          "sections in order: Summary, Timeline (UTC, a table), Impact, Root cause, Evidence (trace IDs), Contributing factors, Remediation steps, "
          "Prevention actions. The first line is a level-1 title naming the root cause. If a `drill` note is present, state clearly that "
          "the incident was produced by fault injection.")


def validate_report(md: str, allowed_ids: set[str]) -> str | None:
    low = md.lower()
    for s in SECTIONS:
        if not re.search(rf"^#+\s.*{re.escape(s.lower())}", low, re.M):
            return f"missing section: {s}"
    unknown = set(TRACE_ID_RE.findall(md)) - allowed_ids
    if unknown:
        return f"cites unknown trace id(s): {sorted(unknown)[:2]}"
    if allowed_ids and not TRACE_ID_RE.search(md):
        return "cites no trace ids"
    return None


class RCAState(TypedDict, total=False):
    trigger: dict[str, Any]
    traces: list[dict[str, Any]]
    incidents: list[dict[str, Any]]
    latency_stats: dict[str, Any] | None
    errors: list[str]
    analysis: dict[str, Any]
    report: str
    writer: str
    meta: dict[str, Any]
    paths: dict[str, str]


class RCAAgent:
    def __init__(self, settings: Settings, *, services: Any = None, reader: TelemetryReader | None = None, llm: Any = None,
                 mcp_events: Callable[[], list[dict[str, Any]]] | None = None, clock: Callable[[], float] = time.time) -> None:
        self.settings, self.services, self.clock = settings, services, clock
        self.reader = reader or RepoReader(lambda: getattr(getattr(services, "telemetry", None), "repo", None))
        self._llm, self._mcp_events = llm, mcp_events
        self.graph = self.build_graph()
        self.reports: list[dict[str, Any]] = []
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._last_open = -1e18
        self._open_reported = False

    # ---- the LangGraph subgraph --------------------------------------------------------------------
    def build_graph(self):
        g = StateGraph(RCAState)
        for name, fn in (("collect", self.collect), ("correlate", self.correlate), ("write_report", self.write_report), ("save", self.save)):
            g.add_node(name, fn)
        g.add_edge(START, "collect")
        g.add_edge("collect", "correlate")
        g.add_edge("correlate", "write_report")   # correlate = timeline/impact + query plans + MCP timeouts + ranked hypotheses
        g.add_edge("write_report", "save")
        g.add_edge("save", END)
        return g.compile()

    async def collect(self, st: RCAState) -> dict[str, Any]:
        trig = st["trigger"]
        obs = getattr(self.services, "observability", None)
        if obs is not None:   # traces of the requests that just finished must be in the store before we read it
            await asyncio.to_thread(obs.flush, 3.0)
        lookback = self.settings.rca_lookback_s
        since = _iso(self.clock() - lookback)
        traces: list[dict[str, Any]] = []
        incidents: list[dict[str, Any]] = []
        stats: dict[str, Any] | None = None
        errors: list[str] = []
        for tenant in trig.get("tenants") or []:
            try:
                rows = await self.reader.traces(tenant, self.settings.rca_max_traces)
                traces += [{**r, "tenant_id": tenant} for r in rows if r.get("ts", "") >= since]
                incidents += await self.reader.incidents(tenant, f"{lookback}s", 50)
                stats = stats or await self.reader.latency_stats(tenant, f"{lookback}s")
            except Exception as exc:   # a partial report beats none
                errors.append(f"{tenant}: {type(exc).__name__}: {str(exc)[:120]}")
                log.warning("rca collect failed for %s: %s", tenant, exc)
        seen: set[str] = set()
        incidents = [i for i in sorted(incidents, key=lambda i: i["ts"]) if not (i["title"] in seen or seen.add(i["title"]))]   # one row per distinct alert
        return {"traces": sorted(traces, key=lambda t: t["ts"]), "incidents": incidents, "latency_stats": stats, "errors": errors}

    async def correlate(self, st: RCAState) -> dict[str, Any]:
        if self._mcp_events is not None:
            ev = self._mcp_events()
        else:
            from src.mcp_servers.client import MCP_EVENTS
            since = self.clock() - self.settings.rca_lookback_s
            ev = [{"tool": e["tool"], "kind": e["kind"], "ts": _iso(e["ts"])} for e in list(MCP_EVENTS) if e["ts"] >= since]
        return {"analysis": analyse(st["traces"], st["incidents"], self.settings, ev, st["trigger"], st.get("latency_stats"))}

    async def write_report(self, st: RCAState) -> dict[str, Any]:
        from src.tools.phi import scrub_phi

        a, trig = st["analysis"], st["trigger"]
        now = self.clock()
        hook = getattr(getattr(self.services, "sre", None), "chaos", None)   # disclose any fault injection inside the evidence window
        chaos = hook.injected_since(now - self.settings.rca_lookback_s) if hook is not None and hasattr(hook, "injected_since") else None
        meta = {"report_id": f"RCA-{dt.datetime.fromtimestamp(now, dt.timezone.utc):%Y%m%dT%H%M%SZ}-{(trig.get('alert') or {}).get('seq', 0)}",
                "generated": _iso(now), "tenants": trig.get("tenants") or [], "lookback_s": self.settings.rca_lookback_s,
                "source": self.reader.source + (f"; read errors: {st['errors']}" if st.get("errors") else ""), "writer": "template", "chaos": chaos}
        md, writer = None, "template (LLM_MODE=mock: the offline mock model cannot write prose)"
        try:
            router = self._llm
            if router is None and self.settings.llm_mode == "live":
                from src.graph.llm import get_llm
                router = get_llm(self.settings.model_copy(update={"synthesis_temperature": 0.0}))   # RCA is always temperature 0
            if router is not None:
                from langchain_core.messages import HumanMessage, SystemMessage
                payload = {**a, "drill": meta["chaos"], "report_meta": {k: meta[k] for k in ("report_id", "generated", "tenants", "source")}}
                r = await router.ainvoke([SystemMessage(content=SYSTEM), HumanMessage(content=json.dumps(payload, default=str))])
                bad = validate_report(r.text, set(a["evidence_trace_ids"]))
                if bad:
                    writer = f"template (LLM output rejected: {bad})"
                else:
                    md, writer = r.text.strip() + "\n", f"LLM {r.model} (temperature 0)"
        except Exception as exc:   # no key / provider down / both models failed: the template always works
            writer = f"template (LLM unavailable: {type(exc).__name__})"
        meta["writer"] = writer
        if md is None:
            md = render_template(a, meta)
        return {"report": scrub_phi(md).redacted_text, "writer": writer, "meta": meta}

    async def save(self, st: RCAState) -> dict[str, Any]:
        def write() -> dict[str, str]:
            d = _resolve(self.settings.rca_dir)
            d.mkdir(parents=True, exist_ok=True)
            path = d / f"{st['meta']['report_id']}.md"
            latest = _resolve(self.settings.rca_latest_path)
            latest.parent.mkdir(parents=True, exist_ok=True)
            for target in (path, latest):   # atomic: GET /rca/latest never sees a half-written file
                tmp = target.with_name(target.name + ".tmp")
                tmp.write_text(st["report"], encoding="utf-8")
                os.replace(tmp, target)
            return {"report": str(path), "latest": str(latest)}
        return {"paths": await asyncio.to_thread(write)}

    # ---- entry points ----------------------------------------------------------------------------------
    async def run(self, trigger: dict[str, Any]) -> RCAState:
        """Generate one report. `trigger` = {"alert": {...}, "tenants": [...]}."""
        out = await self.graph.ainvoke({"trigger": trigger})
        self.reports.append({"report_id": out["meta"]["report_id"], "paths": out["paths"], "writer": out["writer"],
                             "top": (out["analysis"]["hypotheses"] or [{}])[0].get("title")})
        log.warning("rca report written %s", out["paths"]["report"])
        return out

    def attach(self, sre: Any) -> None:
        """Event-driven: subscribe to the SRE agent's alerts."""
        sre.add_listener(self.on_alert)

    def on_alert(self, alert: dict[str, Any], tenants: list[str]) -> None:
        """SRE listener. A report is generated when the circuit OPENs (debounced) and a final one when it has recovered."""
        if alert.get("kind") != "transition" or not tenants:
            return
        now = time.monotonic()
        with self._lock:
            if alert.get("state") == "open":
                if now - self._last_open < self.settings.rca_cooldown_s:
                    return
                self._last_open, self._open_reported = now, True
            elif alert.get("state") == "closed" and self._open_reported:
                self._open_reported = False
            else:
                return
        th = threading.Thread(target=lambda: asyncio.run(self._safe_run({"alert": alert, "tenants": tenants})), name="rca", daemon=True)
        with self._lock:
            self._threads = [t for t in self._threads if t.is_alive()] + [th]
        th.start()

    async def _safe_run(self, trigger: dict[str, Any]) -> None:
        try:
            await self.run(trigger)
        except Exception:
            log.exception("rca run failed")

    def wait_idle(self, timeout: float = 60.0) -> None:
        with self._lock:
            threads = list(self._threads)
        for t in threads:
            t.join(timeout)
