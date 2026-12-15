"""mcp-telemetry-store: metrics, traces and incidents in the Cosmos `telemetry` / `incidents` containers.

Tools: query_metrics, list_incidents, get_recent_traces, write_incident (the only write; idempotent by id).
All tools are tenant-scoped (partition key hospital_tenant_id). `TelemetryRepo` is also what the Observability /
SRE agents use to write metric points and traces.

    python -m src.mcp_servers.telemetry_store [--transport stdio|streamable-http --port 8103]

NOTE: store only redacted text in titles/descriptions/trace previews - never raw PHI.
"""
from __future__ import annotations

import datetime as dt
import re
import uuid
from typing import Annotated, Any, Literal

import numpy as np
from mcp.server.fastmcp import FastMCP
from pydantic import Field

from src.mcp_servers.common import check_tenant, check_text, run_cli
from src.storage.cosmos import PARTITION_KEY_FIELD as PK, DocumentStore, get_document_store

Severity = Literal["critical", "high", "medium", "low"]
SEV_RANK = {"critical": 4, "high": 3, "medium": 2, "low": 1}
METRIC_RE = re.compile(r"^[a-z][a-z0-9_.]{0,63}$")
WINDOW_RE = re.compile(r"^(\d{1,5})\s*([smhd])$")
UNIT = {"s": 1, "m": 60, "h": 3600, "d": 86400}
MAX_WINDOW_S = 30 * 86400
MAX_POINTS_RETURNED = 200


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")  # fixed width => sortable as text


def parse_ts(v: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def parse_window(w: str) -> int:
    m = WINDOW_RE.match(w.strip().lower()) if isinstance(w, str) else None
    if not m:
        raise ValueError("window must look like '30s', '15m', '1h', '7d'")
    secs = int(m.group(1)) * UNIT[m.group(2)]
    if not 1 <= secs <= MAX_WINDOW_S:
        raise ValueError("window must be between 1s and 30d")
    return secs


def parse_since(v: str, now: dt.datetime) -> dt.datetime:
    try:
        return now - dt.timedelta(seconds=parse_window(v)) if WINDOW_RE.match(v.strip().lower()) else parse_ts(v)
    except ValueError as e:
        raise ValueError("since must be a relative window like '24h' or an ISO-8601 timestamp") from e


class TelemetryRepo:
    def __init__(self, docs: DocumentStore | None = None, clock=utcnow) -> None:
        self.docs, self.now = docs or get_document_store(), clock

    # ---- writers (used by agents; metrics/traces are NOT exposed as MCP write tools) ----
    def write_metric(self, tenant_id: str, metric: str, value: float, ts: dt.datetime | None = None,
                     tags: dict[str, Any] | None = None) -> dict[str, Any]:
        if not METRIC_RE.match(metric):
            raise ValueError("metric must match [a-z][a-z0-9_.]{0,63}")
        return self.docs.upsert("telemetry", {
            "id": f"m-{uuid.uuid4().hex[:16]}", PK: check_tenant(tenant_id), "doc_type": "metric", "metric": metric,
            "value": float(value), "ts": iso(ts or self.now()), "tags": tags or {}})

    def write_trace(self, tenant_id: str, trace: dict[str, Any], ts: dt.datetime | None = None) -> dict[str, Any]:
        tid = trace.get("trace_id") or uuid.uuid4().hex
        return self.docs.upsert("telemetry", {**trace, "id": f"t-{tid}", PK: check_tenant(tenant_id), "doc_type": "trace",
                                              "trace_id": tid, "ts": iso(ts or self.now())})

    # ---- readers / tool backends ----
    def query_metrics(self, tenant_id: str, metric: str, window: str = "15m") -> dict[str, Any]:
        check_tenant(tenant_id)
        if not METRIC_RE.match(metric or ""):
            raise ValueError("metric must match [a-z][a-z0-9_.]{0,63}")
        secs, now = parse_window(window), self.now()
        cut = iso(now - dt.timedelta(seconds=secs))
        self.docs.refresh()
        pts = sorted((d for d in self.docs.query("telemetry", tenant_id, {"doc_type": "metric", "metric": metric}) if d["ts"] >= cut),
                     key=lambda d: d["ts"])
        base = {"tenant_id": tenant_id, "metric": metric, "window": window, "window_seconds": secs, "count": len(pts)}
        if not pts:
            return {**base, "stats": None, "points": []}
        v = np.asarray([p["value"] for p in pts], dtype=float)
        stats = {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()), "p50": float(np.percentile(v, 50)),
                 "p95": float(np.percentile(v, 95)), "p99": float(np.percentile(v, 99)), "sum": float(v.sum()),
                 "last": float(v[-1]), "first_ts": pts[0]["ts"], "last_ts": pts[-1]["ts"]}
        return {**base, "stats": stats, "points": [{"ts": p["ts"], "value": p["value"], "tags": p.get("tags", {})} for p in pts[-MAX_POINTS_RETURNED:]]}

    def list_incidents(self, tenant_id: str, severity: str | None = None, since: str | None = None, limit: int = 50) -> dict[str, Any]:
        check_tenant(tenant_id)
        if severity is not None and severity not in SEV_RANK:
            raise ValueError(f"severity must be one of {sorted(SEV_RANK, key=SEV_RANK.get, reverse=True)}")  # type: ignore[arg-type]
        if not 1 <= limit <= 200:
            raise ValueError("limit must be between 1 and 200")
        self.docs.refresh()
        rows = self.docs.query("incidents", tenant_id, {"severity": severity} if severity else None)
        if since:
            cut = iso(parse_since(since, self.now()))
            rows = [r for r in rows if r["ts"] >= cut]
        rows.sort(key=lambda r: (r["ts"], r["id"]), reverse=True)
        keep = ("id", "ts", "severity", "title", "description", "status", "source", "labels")
        return {"tenant_id": tenant_id, "count": min(len(rows), limit), "total": len(rows),
                "incidents": [{k: r.get(k) for k in keep} for r in rows[:limit]]}

    def recent_traces(self, tenant_id: str, n: int = 10) -> dict[str, Any]:
        check_tenant(tenant_id)
        if not 1 <= n <= 100:
            raise ValueError("n must be between 1 and 100")
        self.docs.refresh()
        rows = sorted(self.docs.query("telemetry", tenant_id, {"doc_type": "trace"}), key=lambda r: (r["ts"], r["id"]), reverse=True)[:n]
        return {"tenant_id": tenant_id, "count": len(rows),
                "traces": [{k: v for k, v in r.items() if k not in ("id", PK, "doc_type")} for r in rows]}

    def write_incident(self, tenant_id: str, title: str, severity: str, description: str = "", source: str = "agent",
                       labels: list[str] | None = None, incident_id: str | None = None) -> dict[str, Any]:
        check_tenant(tenant_id)
        if severity not in SEV_RANK:
            raise ValueError("severity must be one of critical/high/medium/low")
        iid = incident_id or f"INC-{uuid.uuid4().hex[:10]}"
        if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,63}$", iid):
            raise ValueError("incident_id must be 3-64 chars of [A-Za-z0-9_-]")
        labels = [check_text(x, "label", 40) for x in (labels or [])][:10]
        existing = self.docs.get("incidents", iid, tenant_id)
        doc = {"id": iid, PK: tenant_id, "ts": existing["ts"] if existing else iso(self.now()),
               "severity": severity, "title": check_text(title, "title", 200), "description": (description or "")[:4000],
               "status": existing["status"] if existing else "open", "source": check_text(source, "source", 60), "labels": labels}
        self.docs.upsert("incidents", doc)
        self.docs.flush()
        return {"incident": {k: doc[k] for k in ("id", "ts", "severity", "title", "status", "source", "labels")},
                "created": existing is None, "tenant_id": tenant_id}


def build_server(host: str = "127.0.0.1", port: int = 8103, repo: TelemetryRepo | None = None) -> FastMCP:
    r = repo or TelemetryRepo()
    mcp = FastMCP("mcp-telemetry-store", host=host, port=port,
                  instructions="Tenant-scoped platform telemetry: metrics, traces, incidents. tenant_id is required on every call.")

    @mcp.tool()
    def query_metrics(
        tenant_id: Annotated[str, Field(description="hospital_tenant_id partition")],
        metric: Annotated[str, Field(description="metric name, e.g. 'latency_ms', 'faithfulness', 'token_reduction_pct'")],
        window: Annotated[str, Field(description="lookback window like '30s', '15m', '1h', '7d'")] = "15m",
    ) -> dict[str, Any]:
        """Aggregate stats (count, min/max/mean, p50/p95/p99, last) and recent points for one metric over a time window."""
        return r.query_metrics(tenant_id, metric, window)

    @mcp.tool()
    def list_incidents(
        tenant_id: Annotated[str, Field(description="hospital_tenant_id partition")],
        severity: Annotated[Severity | None, Field(description="filter by severity")] = None,
        since: Annotated[str | None, Field(description="relative ('24h') or ISO-8601 lower bound on incident time")] = None,
        limit: Annotated[int, Field(ge=1, le=200)] = 50,
    ) -> dict[str, Any]:
        """List incidents newest-first, optionally filtered by severity and start time."""
        return r.list_incidents(tenant_id, severity, since, limit)

    @mcp.tool()
    def get_recent_traces(
        tenant_id: Annotated[str, Field(description="hospital_tenant_id partition")],
        n: Annotated[int, Field(ge=1, le=100)] = 10,
    ) -> dict[str, Any]:
        """The n most recent request traces (latency, cache hit, hops, status, spans)."""
        return r.recent_traces(tenant_id, n)

    @mcp.tool()
    def write_incident(
        tenant_id: Annotated[str, Field(description="hospital_tenant_id partition")],
        title: Annotated[str, Field(max_length=200)],
        severity: Severity,
        description: Annotated[str, Field(max_length=4000, description="redacted text only; never PHI")] = "",
        source: str = "agent",
        labels: list[str] | None = None,
        incident_id: Annotated[str | None, Field(description="optional idempotency key; re-sending the same id updates, not duplicates")] = None,
    ) -> dict[str, Any]:
        """Record an incident (the only write tool). Idempotent when incident_id is supplied."""
        return r.write_incident(tenant_id, title, severity, description, source, labels, incident_id)

    return mcp


def main(argv: list[str] | None = None) -> None:
    run_cli("mcp-telemetry-store", build_server, 8103, argv)


if __name__ == "__main__":
    main()
