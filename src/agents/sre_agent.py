"""SRE agent: health check + circuit breaker for the query pipeline (graph nodes `sre_precheck` and `sre_monitor`).

State machine (per replica):

    CLOSED --(open signal)--> OPEN --(cooldown elapsed)--> HALF_OPEN --(all probes ok)--> CLOSED
       |  normal | throttled      ^                            |
       |                          +-------(a probe fails)------+

Signals, over a rolling window (`sre_window_s`) of pipeline requests (cache hits / refusals are not load signals):
    P95 latency, share of requests whose primary LLM call got HTTP 429, share hit by Cosmos 429 / RU throttling,
    share that ended degraded.  Warn level => CLOSED but *throttled*; open level => OPEN.

Actions
    throttled : max_hops capped to 1 (3 -> 1), aggressive semantic cache, fallback model when the LLM is rate limiting
    OPEN      : everything above + no retrieval / LLM at all: answer from the (aggressive) cache or a degraded response
    HALF_OPEN : `sre_half_open_probes` trial requests (hops 1) are let through, the rest stay degraded; all must succeed
Every transition / mode change writes an incident (source "sre") to the incidents store, off the response path.

Chaos hook (demo): `agent.chaos.configure(latency_ms=..., llm_429_rate=..., cosmos_429_rate=...)`, env CHAOS_* or the admin API
(POST /sre/chaos). Nothing is injected unless CHAOS_ENABLED=true.  All thresholds live in Settings (SRE_* env vars).
"""
from __future__ import annotations

import asyncio
import logging
import random
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

import numpy as np

from src.config import Settings
from src.graph.llm import LLMRateLimitError
from src.graph.services import SREDirective

log = logging.getLogger("healthcare_rag.sre")

THROTTLED_HOPS = 1
THROTTLE_RE = re.compile(r"\b429\b|rate.?limit|too many requests|toomanyrequests|request rate is large|requestratetoolarge|throttl", re.I)
MAX_SAMPLES = 2000


class CircuitState(str, Enum):
    CLOSED = "closed"
    HALF_OPEN = "half_open"
    OPEN = "open"


class CosmosThrottledError(RuntimeError):
    """Cosmos DB HTTP 429 (request rate too large / RU/s exhausted). Raised by the chaos hook; the real SDK error looks the same."""
    status_code = 429


# ------------------------------------------------------------------ chaos
class ChaosHook:
    """Injects latency and 429s into the retrieval (Cosmos / graph) and LLM stages so the breaker can be demoed on demand."""

    def __init__(self, settings: Settings, rng: Callable[[], float] = random.random) -> None:
        self.enabled = settings.chaos_enabled
        self._rng, self._lock = rng, threading.Lock()
        self.latency_ms = settings.chaos_latency_ms if self.enabled else 0.0
        self.llm_429_rate = settings.chaos_llm_429_rate if self.enabled else 0.0
        self.cosmos_429_rate = settings.chaos_cosmos_429_rate if self.enabled else 0.0
        self.fallback_429_too = settings.chaos_fallback_429_too if self.enabled else False
        self.mcp_timeout_rate = settings.chaos_mcp_timeout_rate if self.enabled else 0.0
        self.history: deque[dict[str, Any]] = deque(maxlen=50)   # every configure/clear, so incident reports can disclose injected faults
        if self._active():
            self._note("env")

    def configure(self, *, latency_ms: float | None = None, llm_429_rate: float | None = None, cosmos_429_rate: float | None = None,
                  fallback_429_too: bool | None = None, mcp_timeout_rate: float | None = None) -> dict[str, Any]:
        if not self.enabled:
            raise PermissionError("chaos is disabled (set CHAOS_ENABLED=true)")
        for name, v in (("llm_429_rate", llm_429_rate), ("cosmos_429_rate", cosmos_429_rate), ("mcp_timeout_rate", mcp_timeout_rate)):
            if v is not None and not 0 <= v <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if latency_ms is not None and not 0 <= latency_ms <= 60_000:
            raise ValueError("latency_ms must be between 0 and 60000")
        with self._lock:
            self.latency_ms = self.latency_ms if latency_ms is None else float(latency_ms)
            self.llm_429_rate = self.llm_429_rate if llm_429_rate is None else float(llm_429_rate)
            self.cosmos_429_rate = self.cosmos_429_rate if cosmos_429_rate is None else float(cosmos_429_rate)
            self.fallback_429_too = self.fallback_429_too if fallback_429_too is None else bool(fallback_429_too)
            self.mcp_timeout_rate = self.mcp_timeout_rate if mcp_timeout_rate is None else float(mcp_timeout_rate)
        log.warning("chaos configured: %s", self.snapshot())
        self._note("set")
        return self.snapshot()

    def clear(self) -> dict[str, Any]:
        with self._lock:
            self.latency_ms = self.llm_429_rate = self.cosmos_429_rate = self.mcp_timeout_rate = 0.0
            self.fallback_429_too = False
        self._note("cleared")
        return self.snapshot()

    def _active(self) -> dict[str, Any]:
        return {k: v for k, v in self.snapshot().items() if k != "enabled" and v}

    def _note(self, what: str) -> None:
        self.history.append({"ts": time.time(), "what": what, "config": self._active()})

    def injected_since(self, since_epoch: float) -> str | None:
        """Human-readable list of fault injections at/after `since_epoch` (or still active); None if the platform was never perturbed."""
        rows = [h for h in self.history if h["ts"] >= since_epoch]
        if not rows and not self._active():
            return None
        def fmt(h: dict[str, Any]) -> str:
            ts = time.strftime("%H:%M:%SZ", time.gmtime(h["ts"]))
            return f"{ts} {h['what']}" + (": " + ", ".join(f"{k}={v}" for k, v in h["config"].items()) if h["config"] else "")
        return "; ".join(fmt(h) for h in rows) or "currently active: " + ", ".join(f"{k}={v}" for k, v in self._active().items())

    def snapshot(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "latency_ms": self.latency_ms, "llm_429_rate": self.llm_429_rate,
                "cosmos_429_rate": self.cosmos_429_rate, "fallback_429_too": self.fallback_429_too,
                "mcp_timeout_rate": self.mcp_timeout_rate}

    async def retrieval_fault(self) -> None:
        if self.latency_ms > 0:
            await asyncio.sleep(self.latency_ms / 1000)
        if self.cosmos_429_rate > 0 and self._rng() < self.cosmos_429_rate:
            raise CosmosThrottledError("429 RequestRateTooLarge: request rate is large, RU/s exhausted (chaos)")

    async def mcp_fault(self, tool: str) -> None:
        if self.mcp_timeout_rate > 0 and self._rng() < self.mcp_timeout_rate:
            await asyncio.sleep(min(self.latency_ms, 200) / 1000)   # a hung call burns time before it gives up
            raise TimeoutError(f"MCP tool {tool!r} timed out (chaos)")

    async def llm_fault(self, role: str) -> None:
        if self.llm_429_rate > 0 and (role == "primary" or self.fallback_429_too) and self._rng() < self.llm_429_rate:
            raise LLMRateLimitError("429 Too Many Requests (chaos)")


# ------------------------------------------------------------------ rolling window
@dataclass
class Sample:
    ts: float
    latency_ms: float
    llm_429: bool          # the primary model answered 429 (the fallback may still have saved the request)
    llm_429_hard: bool     # ... and nothing saved it: the request ended degraded
    cosmos_429: bool
    failed: bool


@dataclass
class WindowStats:
    n: int = 0
    p95_ms: float = 0.0
    llm_429_rate: float = 0.0
    llm_429_hard_rate: float = 0.0
    cosmos_429_rate: float = 0.0
    failure_rate: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {"requests": self.n, "p95_ms": round(self.p95_ms, 1), "llm_429_rate": round(self.llm_429_rate, 3),
                "llm_429_unrecovered_rate": round(self.llm_429_hard_rate, 3),
                "cosmos_429_rate": round(self.cosmos_429_rate, 3), "failure_rate": round(self.failure_rate, 3)}


class SREAgent:
    """Implements the graph's SREHook protocol (before / on_error) plus admit (pre-retrieval) and observe (post-exec)."""

    def __init__(self, settings: Settings, *, clock: Callable[[], float] = time.monotonic, chaos: ChaosHook | None = None,
                 repo_getter: Callable[[], Any] | None = None) -> None:
        self.settings, self.clock = settings, clock
        self.chaos = chaos or ChaosHook(settings)
        self._repo_getter = repo_getter
        self._lock = threading.RLock()
        self._samples: deque[Sample] = deque(maxlen=MAX_SAMPLES)
        self._state = CircuitState.CLOSED
        self._throttled = False
        self._reasons: tuple[str, ...] = ()
        self._opened_at = self._half_opened_at = 0.0
        self._probes_admitted = self._probe_successes = 0
        self._events: deque[dict[str, Any]] = deque(maxlen=50)
        self._alerts: list[dict[str, Any]] = []
        self._threads: list[threading.Thread] = []
        self._tenants: dict[str, float] = {}
        self._listeners: list[Callable[[dict[str, Any], list[str]], None]] = []
        self._seq = 0
        self.counters = {"requests": 0, "degraded_served": 0, "opens": 0, "stage_errors": 0}

    # ---- wiring -------------------------------------------------------------------------------
    def bind(self, services: Any) -> None:
        """Incidents are written to the store behind services.telemetry (read lazily: tests / API swap it)."""
        self._repo_getter = lambda: getattr(services.telemetry, "repo", None)

    def add_listener(self, fn: Callable[[dict[str, Any], list[str]], None]) -> None:
        """Event hook: `fn(alert, tenants)` runs on the alert thread after the incidents are written (RCA agent trigger)."""
        self._listeners.append(fn)

    # ---- thresholds / state ---------------------------------------------------------------------
    @property
    def circuit_state(self) -> str:
        with self._lock:
            self._tick()
            return self._state.value

    def _stats(self, now: float) -> WindowStats:
        cut = now - self.settings.sre_window_s
        rows = [x for x in self._samples if x.ts >= cut]
        if not rows:
            return WindowStats()
        n = len(rows)
        return WindowStats(n, float(np.percentile([x.latency_ms for x in rows], 95)), sum(x.llm_429 for x in rows) / n,
                           sum(x.llm_429_hard for x in rows) / n, sum(x.cosmos_429 for x in rows) / n, sum(x.failed for x in rows) / n)

    def _signals(self, st: WindowStats) -> tuple[list[str], list[str]]:
        s = self.settings
        if st.n < s.sre_min_samples:
            return [], []
        open_, warn = [], []
        # (signal, value, warn threshold, open threshold). A primary-model 429 that the fallback absorbed only warns (-> fallback
        # routing); the circuit opens on 429s nothing recovered from, Cosmos throttling, slow requests or degraded answers.
        for label, val, w, o in (("p95_latency", st.p95_ms, s.sre_p95_warn_ms, s.sre_p95_open_ms),
                                 ("llm_429_rate", st.llm_429_rate, s.sre_llm_429_warn, None),
                                 ("llm_429_unrecovered_rate", st.llm_429_hard_rate, None, s.sre_llm_429_open),
                                 ("cosmos_429_rate", st.cosmos_429_rate, s.sre_cosmos_429_warn, s.sre_cosmos_429_open),
                                 ("failure_rate", st.failure_rate, None, s.sre_failure_open)):
            txt = f"{label}={val:.0f}ms" if label == "p95_latency" else f"{label}={val:.2f}"
            if o is not None and val >= o:
                open_.append(txt)
            elif w is not None and val >= w:
                warn.append(txt)
        return open_, warn

    def _tick(self) -> None:
        """Time-based transitions and window evaluation. Caller holds the lock."""
        now, s = self.clock(), self.settings
        if self._state is CircuitState.OPEN and now - self._opened_at >= s.sre_open_cooldown_s:
            self._transition(CircuitState.HALF_OPEN, "cooldown elapsed; admitting probe requests")
        elif (self._state is CircuitState.HALF_OPEN and self._probes_admitted >= s.sre_half_open_probes
              and now - self._half_opened_at > max(s.sre_open_cooldown_s, 1.0)):
            self._probes_admitted = self._probe_successes   # probes that never reported back must not wedge the breaker
            self._half_opened_at = now
        if self._state is CircuitState.CLOSED:
            open_, warn = self._signals(self._stats(now))
            if open_:
                self._transition(CircuitState.OPEN, "open threshold exceeded: " + ", ".join(open_), reasons=tuple(open_))
            else:
                self._set_throttled(bool(warn), tuple(warn))

    def _transition(self, new: CircuitState, why: str, reasons: tuple[str, ...] = ()) -> None:
        old, now = self._state, self.clock()
        if old is new:
            return
        self._state = new
        if new is CircuitState.OPEN:
            self._opened_at, self.counters["opens"] = now, self.counters["opens"] + 1
            self._reasons = reasons or self._reasons
            self._throttled = False
            sev, title = "critical", "SRE: circuit OPEN - serving cached/degraded responses"
        elif new is CircuitState.HALF_OPEN:
            self._half_opened_at, self._probes_admitted, self._probe_successes = now, 0, 0
            sev, title = "low", "SRE: circuit HALF_OPEN - probing recovery"
        else:
            self._samples.clear()   # the failures that tripped the breaker must not re-trip it
            self._throttled, self._reasons = False, ()
            sev, title = "low", "SRE: circuit CLOSED - recovered"
        self._record_event("transition", {"from": old.value, "to": new.value, "why": why}, sev, title, why, new.value)

    def _set_throttled(self, on: bool, reasons: tuple[str, ...]) -> None:
        if on != self._throttled:
            self._throttled = on
            why = ("load detected: " + ", ".join(reasons)) if on else "load back under thresholds"
            self._record_event("throttle", {"throttled": on, "why": why}, "medium" if on else "low",
                               "SRE: throttling engaged (max_hops->1, aggressive cache)" if on else "SRE: throttling cleared", why)
        if on:
            self._reasons = reasons

    def _record_event(self, kind: str, data: dict[str, Any], severity: str, title: str, why: str, state: str | None = None) -> None:
        self._seq += 1
        ev = {"ts": time.time(), "kind": kind, **data}
        self._events.append(ev)
        self._alerts.append({"seq": self._seq, "ts": ev["ts"], "state": state, "reasons": list(self._reasons), "severity": severity, "title": title, "kind": kind, "labels": ["sre", kind],
                             "description": f"{why}. window={self._stats(self.clock()).as_dict()}; actions={self._actions()}"})
        log.warning("sre %s", {"event": kind, **data})

    def _actions(self) -> dict[str, Any]:
        d = self._directive()
        return {"max_hops_cap": d.max_hops_cap, "fallback_model": d.prefer_fallback_model, "aggressive_cache": d.aggressive_cache,
                "serve_degraded": self._state is CircuitState.OPEN}

    # ---- directives -------------------------------------------------------------------------------
    def _directive(self) -> SREDirective:
        st, s = self._state, self.settings
        stats = self._stats(self.clock())
        if st is CircuitState.CLOSED and not self._throttled:
            return SREDirective()
        llm_pressure = stats.n >= s.sre_min_samples and stats.llm_429_rate >= s.sre_llm_429_warn
        mode = {"closed": "throttled", "open": "open", "half_open": "probing"}[st.value]
        # HALF_OPEN probes deliberately try the primary model: that is what tells us the 429 storm is over
        return SREDirective(st.value, THROTTLED_HOPS, prefer_fallback_model=st is CircuitState.OPEN or
                            (st is CircuitState.CLOSED and llm_pressure),
                            serve_degraded=st is CircuitState.OPEN, aggressive_cache=True, mode=mode, reasons=self._reasons)

    def before(self, stage: str, state: dict[str, Any]) -> SREDirective:
        """Stage hook (retrieve / synthesize): the current actions. Never blocks, never raises."""
        with self._lock:
            self._tick()
            return self._directive()

    def admit(self, state: dict[str, Any]) -> SREDirective:
        """Pre-retrieval health check: decides how this request may run (hop cap, model, cache, degraded, probe)."""
        with self._lock:
            self._tick()
            self.counters["requests"] += 1
            if state.get("tenant_id"):
                self._tenants[state["tenant_id"]] = time.time()
            d = self._directive()
            if self._state is CircuitState.HALF_OPEN:
                if self._probes_admitted < self.settings.sre_half_open_probes:
                    self._probes_admitted += 1
                    d.probe, d.serve_degraded = True, False
                else:
                    d.serve_degraded = True
            return d

    def on_error(self, stage: str, state: dict[str, Any], exc: BaseException) -> None:
        with self._lock:
            self.counters["stage_errors"] += 1
        from src.tools.phi import scrub_phi   # exception text can echo user input: never log it raw

        log.warning("sre stage error stage=%s %s: %s", stage, type(exc).__name__, scrub_phi(str(exc)[:200]).redacted_text)

    # ---- chaos passthroughs used by the nodes -----------------------------------------------------
    async def retrieval_fault(self) -> None:
        await self.chaos.retrieval_fault()

    async def llm_fault(self, role: str) -> None:
        await self.chaos.llm_fault(role)

    async def mcp_fault(self, tool: str) -> None:
        await self.chaos.mcp_fault(tool)

    # ---- post-execution monitor ---------------------------------------------------------------------
    async def observe(self, state: dict[str, Any]) -> dict[str, Any]:
        """Record the outcome of the request, drive the state machine, flush alerts in the background."""
        try:
            self._observe(state)
        except Exception:   # the monitor must never fail a user request
            log.exception("sre observe failed")
        self._flush_async()
        return {"circuit_state": self.circuit_state, "metrics": {"sre": self.summary()}}

    def _observe(self, state: dict[str, Any]) -> None:
        sre = state.get("sre") or {}
        m, trace = state.get("metrics", {}), state.get("trace", [])
        probe, ran_pipeline = bool(sre.get("probe")), "retrieve" in trace or "synthesize" in trace
        if sre.get("serve_degraded"):
            with self._lock:
                self.counters["degraded_served"] += 1
        err = str(state.get("error") or "")
        hard_429 = "llm_error" in m and bool(THROTTLE_RE.search(err))
        llm_429 = hard_429 or bool(THROTTLE_RE.search(str(m.get("primary_error") or "")))
        cosmos_429 = "retrieve_error" in m and bool(THROTTLE_RE.search(err))
        failed = state.get("status") == "degraded" and ran_pipeline
        latency = (time.time() - m["started_at"]) * 1000 if "started_at" in m else 0.0
        with self._lock:
            if probe and not ran_pipeline:   # answered by the cache / refused: says nothing about health, give the slot back
                self._probes_admitted = max(0, self._probes_admitted - 1)
            if not ran_pipeline or sre.get("serve_degraded"):
                return
            ok = not (failed or llm_429 or cosmos_429) and latency < self.settings.sre_p95_warn_ms
            if probe and self._state is CircuitState.HALF_OPEN:
                if not ok:
                    self._transition(CircuitState.OPEN, f"probe failed (latency={latency:.0f}ms llm_429={llm_429} cosmos_429={cosmos_429} "
                                                       f"failed={failed})")
                else:
                    self._probe_successes += 1
                    if self._probe_successes >= self.settings.sre_half_open_probes:
                        self._transition(CircuitState.CLOSED, f"{self._probe_successes} probes succeeded")
            elif self._state is CircuitState.CLOSED:
                self._samples.append(Sample(self.clock(), latency, llm_429, hard_429, cosmos_429, failed))
                self._tick()

    # ---- alerts -> incidents store -------------------------------------------------------------------
    def _flush_async(self) -> None:
        with self._lock:
            if not self._alerts:
                return
            batch, self._alerts = self._alerts, []
            tenants = [t for t, ts in self._tenants.items() if time.time() - ts < 3600]
            self._threads = [t for t in self._threads if t.is_alive()]
        th = threading.Thread(target=self._write_incidents, args=(batch, tenants), name="sre-alerts", daemon=True)
        th.start()
        with self._lock:
            self._threads.append(th)

    def _write_incidents(self, batch: list[dict[str, Any]], tenants: list[str]) -> None:
        repo = self._repo_getter() if self._repo_getter else None
        for a in batch:
            for t in (tenants if repo is not None else []):   # health is platform-wide; every tenant that was active sees it in its own partition
                try:
                    repo.write_incident(t, a["title"], a["severity"], a["description"], "sre", a["labels"],
                                        f"INC-sre-{a['kind']}-{int(time.time())}-{a['seq']}")
                except Exception as exc:   # alerting must never take the service down
                    log.warning("sre alert write failed tenant=%s: %s", t, exc)
            for fn in self._listeners:   # event-driven consumers (RCA); a failing listener must not stop the others
                try:
                    fn(a, tenants)
                except Exception:
                    log.exception("sre alert listener failed")

    def drain(self, timeout: float = 5.0) -> None:
        """Wait for background alert writes (tests, shutdown)."""
        self._flush_async()
        with self._lock:
            threads = list(self._threads)
        for t in threads:
            t.join(timeout)

    # ---- introspection -----------------------------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {"state": self._state.value, "throttled": self._throttled, **self._stats(self.clock()).as_dict()}

    def status(self) -> dict[str, Any]:
        s = self.settings
        with self._lock:
            self._tick()
            return {"state": self._state.value, "mode": self._directive().mode, "reasons": list(self._reasons),
                    "window": self._stats(self.clock()).as_dict(), "actions": self._actions(),
                    "probes": {"admitted": self._probes_admitted, "succeeded": self._probe_successes, "needed": s.sre_half_open_probes},
                    "thresholds": {k: getattr(s, k) for k in type(s).model_fields if k.startswith("sre_")},
                    "chaos": self.chaos.snapshot(), "counters": dict(self.counters), "events": list(self._events)[-10:]}

    def reset(self) -> None:
        """Operator override: back to CLOSED with an empty window."""
        with self._lock:
            self._samples.clear()
            self._state, self._throttled, self._reasons = CircuitState.CLOSED, False, ()
            self._probes_admitted = self._probe_successes = 0
