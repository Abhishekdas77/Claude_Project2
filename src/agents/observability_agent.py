"""Observability agent: the asynchronous post-execution node of the LangGraph workflow.

For every query it builds ONE structured JSON trace and ships it to every sink:
    * Cosmos DB `telemetry` container (+ metric points)  - via `Services.telemetry` (in-memory stand-in in local mode)
    * Azure Monitor / Application Insights               - azure-monitor-opentelemetry span + metrics (BACKEND=azure)
    * local JSONL file `<LOCAL_DATA_DIR>/telemetry/traces.jsonl` (BACKEND=local)

Trace contents: stage latency (graph traversal / MCP calls / LLM synthesis / verification / cache), token burn, cache hit
ratio, rolling Faithfulness and Context-Recall, token-reduction %, SRE state and all hyperparameters.

Guarantees
    * Never blocks the response path: the node only builds a small allow-listed dict and puts it on a bounded queue; a daemon
      worker thread does the heavy work (tiktoken, PHI scrub, cache stats) and every sink write. A full queue drops the trace
      (counted in `stats()["dropped"]`), a failing sink is logged and counted - neither ever reaches the user.
    * Never logs raw PHI: the record is built from an allow-list (the query appears only as a SHA-256 prefix, the answer
      only as a token count) and every string in it is passed through `scrub_phi` before any sink sees it.

Context recall online is a proxy (no gold answers at serving time): the share of the question's linked entities that are
covered by at least one retained triple. The true Recall@K comes from the golden set (`make kpis`); `record_recall()` lets
an eval feed those exact values into the same rolling window.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import queue
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable

from src.config import Settings

log = logging.getLogger(__name__)
obs_log = logging.getLogger("healthcare_rag.observability")

STAGES = {   # stage label -> graph nodes that make it up
    "guard_ms": ("red_team_guard", "phi_scrub_input", "sre_precheck"),
    "cache_lookup_ms": ("cache_lookup",),
    "mcp_calls_ms": ("entity_linking",),          # mcp-clinical-terminology
    "graph_traversal_ms": ("retrieve", "prune_and_budget"),
    "llm_synthesis_ms": ("synthesize",),
    "verification_ms": ("verify",),
}
RAW_KEYS = {"trace_id", "query_sha", "tenant_id", "ts"}   # opaque ids: skipped by the PHI scrubber


# ------------------------------------------------------------------ sinks (same `emit(tenant_id, record)` shape as Services.telemetry)
class JsonlFileSink:
    """Local-mode sink: one JSON object per line."""

    def __init__(self, path: str | Path) -> None:
        self.path, self._lock = Path(path), threading.Lock()

    def emit(self, tenant_id: str, record: dict[str, Any]) -> None:
        line = json.dumps({"ts": dt.datetime.now(dt.timezone.utc).isoformat(), "hospital_tenant_id": tenant_id, **record}, default=str)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """OpenTelemetry attributes must be flat primitives: nested dicts -> dotted keys, lists -> JSON strings, None dropped."""
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(v, default=str)
        elif isinstance(v, (str, bool, int, float)):
            out[key] = v
        elif v is not None:
            out[key] = str(v)
    return out


class AzureMonitorSink:
    """Application Insights through azure-monitor-opentelemetry: one span per query (attributes = the whole trace) plus metrics.

    `tracer`/`meter` are injectable for tests; by default `configure_azure_monitor` wires the global providers."""

    def __init__(self, connection_string: str, tracer: Any = None, meter: Any = None) -> None:
        if tracer is None or meter is None:
            from azure.monitor.opentelemetry import configure_azure_monitor
            from opentelemetry import metrics, trace

            configure_azure_monitor(connection_string=connection_string)
            tracer, meter = trace.get_tracer("healthcare_rag.observability"), metrics.get_meter("healthcare_rag.observability")
        self.tracer = tracer
        self._hist = {name: meter.create_histogram(f"rag.{name}", unit=unit) for name, unit in
                      (("latency_ms", "ms"), ("tokens_total", "tokens"), ("token_reduction_pct", "%"), ("faithfulness", "1"))}
        self._requests = meter.create_counter("rag.requests")

    def emit(self, tenant_id: str, record: dict[str, Any]) -> None:
        end = time.time_ns()
        start = end - int(float(record.get("latency_ms") or 0) * 1e6)
        attrs = {"hospital_tenant_id": tenant_id, **flatten(record)}
        span = self.tracer.start_span("rag.query", start_time=start, attributes=attrs)
        try:
            if record.get("status") == "degraded":
                span.set_attribute("error", True)
        finally:
            span.end(end_time=end)
        tags = {"hospital_tenant_id": tenant_id, "status": str(record.get("status")), "cache_hit": bool(record.get("cache_hit"))}
        self._requests.add(1, tags)
        for name, h in self._hist.items():
            v = record.get(name)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                h.record(float(v), tags)


def default_sinks(settings: Settings) -> list[Any]:
    """Sinks besides Services.telemetry (the Cosmos store)."""
    if settings.backend == "azure":
        cs = settings.applicationinsights_connection_string
        if cs is None or not cs.get_secret_value():
            log.warning("APPLICATIONINSIGHTS_CONNECTION_STRING not set: Azure Monitor export disabled")
            return []
        try:
            return [AzureMonitorSink(cs.get_secret_value())]
        except Exception as exc:   # missing package / bad string must not stop the API from starting
            log.warning("Azure Monitor export disabled: %s: %s", type(exc).__name__, exc)
            return []
    if settings.telemetry_file_sink:
        return [JsonlFileSink(Path(settings.local_data_dir) / "telemetry" / "traces.jsonl")]
    return []


# ------------------------------------------------------------------ agent
class ObservabilityAgent:
    def __init__(self, settings: Settings, sinks: list[Any] | None = None) -> None:
        self.settings = settings
        self.sinks = default_sinks(settings) if sinks is None else sinks
        self._q: queue.Queue[Callable[[], None]] = queue.Queue(maxsize=settings.telemetry_queue_size)
        self._worker: threading.Thread | None = None
        self._flushables: dict[int, Any] = {}      # telemetry sinks with flush(), persisted when the queue goes idle
        self._last_flush = 0.0
        self._lock = threading.Lock()
        w = settings.telemetry_rolling_window
        self._faith: dict[str, deque[float]] = {}
        self._recall: dict[str, deque[float]] = {}
        self._cache: dict[str, deque[int]] = {}
        self._window = w
        self.counters = {"queued": 0, "written": 0, "dropped": 0, "sink_errors": 0}

    # ---- rolling KPIs -----------------------------------------------------------------------------------
    def _roll(self, store: dict[str, deque], tenant: str, v: float | None) -> None:
        d = store.setdefault(tenant, deque(maxlen=self._window))
        if v is not None:
            d.append(v)

    @staticmethod
    def _mean(d: deque | None) -> float | None:
        return round(sum(d) / len(d), 4) if d else None

    def rolling(self, tenant_id: str) -> dict[str, Any]:
        with self._lock:
            return {"window": self._window, "faithfulness": self._mean(self._faith.get(tenant_id)),
                    "context_recall": self._mean(self._recall.get(tenant_id)), "cache_hit_ratio": self._mean(self._cache.get(tenant_id)),
                    "requests": len(self._cache.get(tenant_id) or ())}

    def record_recall(self, tenant_id: str, value: float) -> None:
        """Feed an exact Recall@K (golden-set eval) into the rolling window."""
        with self._lock:
            self._roll(self._recall, tenant_id, float(value))

    @staticmethod
    def context_recall(state: dict[str, Any]) -> float | None:
        seeds = set(state.get("seed_entities") or [])
        sub = state.get("subgraph")
        if not seeds or not sub:
            return None
        covered = {x for t in sub.get("triples", []) for x in (t.get("head"), t.get("tail"))}
        return round(len(seeds & covered) / len(seeds), 4)

    # ---- the graph node ---------------------------------------------------------------------------------
    async def node(self, state: dict[str, Any], sv: Any) -> dict[str, Any]:
        """Runs after the answer is final. Does O(1) work in memory and hands everything else to the worker thread."""
        m = dict(state.get("metrics", {}))
        tenant = state["tenant_id"]
        if "prompt_tokens_baseline" in m:   # an LLM call (or a cache hit that avoided one) happened: log the exact reduction
            e = sv.ledger.record(tenant, m["prompt_tokens_baseline"], m.get("prompt_tokens_sent", 0), bool(state.get("cache_hit")))
            m.update(tokens_baseline=e["baseline_tokens"], tokens_context=e["optimized_tokens"], token_reduction_pct=e["reduction_pct"])
        faith, recall = state.get("faithfulness"), self.context_recall(state)
        cache_hit = bool(state.get("cache_hit"))
        with self._lock:
            self._roll(self._faith, tenant, faith)
            self._roll(self._recall, tenant, recall)
            self._roll(self._cache, tenant, int(cache_hit))
        node_ms = m.get("node_ms", {})
        sre = state.get("sre") or {}
        rec = {
            "trace_id": uuid.uuid4().hex, "tenant_id": tenant, "status": state.get("status", "unknown"),
            "query_sha": hashlib.sha256(state.get("redacted_query", state["query"]).encode()).hexdigest()[:16],   # never the text
            "latency_ms": round((time.time() - m.get("started_at", time.time())) * 1000, 2),
            "stage_ms": {k: round(sum(node_ms.get(n, 0.0) for n in names), 3) for k, names in STAGES.items()},
            "cache_hit": cache_hit, "guard_category": (state.get("guard_verdict") or {}).get("category"),
            "faithfulness": faith, "faithfulness_ok": None if faith is None else faith >= sv.settings.faithfulness_threshold,
            "context_recall": recall, "rolling": self.rolling(tenant),
            "hops": state.get("hops"), "hops_requested": m.get("hops_requested", state.get("hops")), "retries": state.get("retries"),
            "circuit_state": state.get("circuit_state"), "sre_mode": sre.get("mode"),
            "token_reduction_pct": m.get("token_reduction_pct"), "tokens_baseline": m.get("tokens_baseline"),
            "tokens_context": m.get("tokens_context"), "model": m.get("model"), "fallback_used": m.get("fallback_used"),
            "error": (str(state["error"])[:300] if state.get("error") else None),
            "query_plan": _anonymise_plan(m.get("query_plan")),                       # graph traversal plan of the (last) retrieval, see retriever.plan
            "mcp_fallback": bool(m.get("terminology_fallback")), "mcp_error": m.get("mcp_error"),   # mcp-clinical-terminology call failed
            "hyperparameters": sv.settings.hyperparameters(),
            "path": state.get("trace", []), "node_ms": node_ms,
        }
        r = rec["rolling"]   # flat copies -> they become metric points in the telemetry store
        rec.update(rolling_faithfulness=r["faithfulness"], rolling_context_recall=r["context_recall"], rolling_cache_hit_ratio=r["cache_hit_ratio"])
        answer = state.get("answer", "")
        self._submit(lambda: self._ship(tenant, rec, answer, sv))
        return {"metrics": {"latency_ms": rec["latency_ms"], "trace_id": rec["trace_id"],
                            **{k: m[k] for k in ("tokens_baseline", "tokens_context", "token_reduction_pct") if k in m}}}

    # ---- worker side ------------------------------------------------------------------------------------------
    def _ship(self, tenant: str, rec: dict[str, Any], answer: str, sv: Any) -> None:
        """Runs on the worker thread: enrich, scrub, write to every sink."""
        from src.pipelines.ingest.tokens import count_tokens

        completion = count_tokens(answer) if answer else 0
        sent = rec.get("tokens_context") or 0
        rec["tokens"] = {"baseline": rec.get("tokens_baseline"), "prompt": sent, "completion": completion, "total": sent + completion,
                         "reduction_pct": rec.get("token_reduction_pct")}
        rec["tokens_total"] = sent + completion
        if sv.cache is not None:
            try:
                st = sv.cache.stats(tenant)
                rec["cache_store"] = {k: st[k] for k in ("hits", "misses", "hit_rate", "entries")}
            except Exception as exc:   # a cache outage is the SRE agent's problem, not a reason to lose the trace
                log.debug("cache stats unavailable: %s", exc)
        rec = _scrub_deep(rec)
        obs_log.info(json.dumps({"event": "request_completed", **rec}, default=str))
        flat = {k: v for k, v in rec.items() if v is not None}
        if hasattr(sv.telemetry, "flush"):
            self._flushables[id(sv.telemetry)] = sv.telemetry
        for sink in [sv.telemetry, *self.sinks]:
            try:
                sink.emit(tenant, flat)
            except Exception as exc:
                with self._lock:
                    self.counters["sink_errors"] += 1
                log.warning("telemetry sink %s failed: %s: %s", type(sink).__name__, type(exc).__name__, exc)
        with self._lock:
            self.counters["written"] += 1

    def _submit(self, job: Callable[[], None]) -> bool:
        self._ensure_worker()
        try:
            self._q.put_nowait(job)
        except queue.Full:   # shed telemetry, never the user's request
            with self._lock:
                self.counters["dropped"] += 1
            return False
        with self._lock:
            self.counters["queued"] += 1
        return True

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._run, name="observability-worker", daemon=True)
                self._worker.start()

    def _run(self) -> None:
        while True:
            job = self._q.get()
            try:
                job()
            except Exception:
                log.exception("observability job failed")
            finally:
                self._q.task_done()
            if self._q.empty():
                self._persist(False)

    def _persist(self, force: bool) -> None:
        """Write the local store to disk (at most every 2 s unless forced) - lets other processes read fresh telemetry."""
        if not self._flushables or (not force and time.monotonic() - self._last_flush < 2.0):
            return
        self._last_flush = time.monotonic()
        for sink in list(self._flushables.values()):
            try:
                sink.flush()
            except Exception as exc:
                log.warning("telemetry persist failed: %s", exc)

    def flush(self, timeout: float = 5.0) -> bool:
        """Block until queued traces are written (tests, shutdown). Returns False on timeout."""
        end = time.monotonic() + timeout
        while self._q.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.005)
        self._persist(True)
        return not self._q.unfinished_tasks

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {**self.counters, "pending": self._q.unfinished_tasks, "sinks": [type(s).__name__ for s in self.sinks]}


def _anonymise_plan(plan: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep the shape of the traversal (fan-out, timings) but not which entities the question named."""
    if not plan:
        return None
    def tag(seed: str) -> str:
        return f"{seed.split(':', 1)[0]}#{hashlib.sha1(seed.encode()).hexdigest()[:6]}"
    out = {k: v for k, v in plan.items() if k not in ("seeds", "missing_seeds", "per_seed")}
    out["seed_count"], out["missing_seed_count"] = len(plan.get("seeds", [])), len(plan.get("missing_seeds", []))
    out["per_seed"] = [{**ps, "seed": tag(ps["seed"])} for ps in plan.get("per_seed", [])]
    return out


def _scrub_deep(obj: Any, key: str = "") -> Any:
    from src.tools.phi import scrub_phi

    if isinstance(obj, dict):
        return {k: _scrub_deep(v, k) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub_deep(v, key) for v in obj]
    if isinstance(obj, str) and key not in RAW_KEYS:
        return scrub_phi(obj).redacted_text
    return obj
