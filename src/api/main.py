"""FastAPI service for the Healthcare Graph RAG.

    uvicorn src.api.main:app            # services are built at startup from the persisted index (`make ingest`)
    create_app(services=...)            # tests / embedding: inject Services, no index load

Auth: `X-API-Key` (see Settings.api_keys); keys carry a role (admin|user) and a tenant allow-list, and the tenant used for retrieval
always comes from the authorised request, never from model output. Every response carries X-Request-ID; logs are JSON lines.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.api.kpi import build_kpis
from src.api.logging_setup import configure_logging, request_id_var
from src.api.schemas import (ChaosRequest, ConfigPatch, ConfigResponse, QueryRequest, QueryResponse, RedTeamRequest, TENANT_PATTERN)
from src.api.security import Auth, Principal, require_admin, require_tenant
from src.config import HYPERPARAMETER_FIELDS, Settings, get_settings
from src.graph.llm import get_llm
from src.graph.services import RepoTelemetrySink, Services
from src.graph.workflow import compile_graph, export_dag, run_query

log = logging.getLogger("healthcare_rag.api")
VERSION = "0.1.0"
RID_RE = re.compile(r"^[A-Za-z0-9_.-]{8,64}$")
TENANT_RE = re.compile(TENANT_PATTERN)
WINDOW_RE = re.compile(r"^\d{1,4}[smhd]$")
REINDEX_FIELDS = {"chunk_size", "chunk_overlap"}          # only affect the next ingest
RCA_PATH = Path(__file__).resolve().parents[2] / "docs" / "RCA_report.md"
TELEMETRY_METRICS = ("latency_ms", "faithfulness", "token_reduction_pct", "cache_hit", "hops", "retries")


def _err(status: int, code: str, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message, "request_id": request_id_var.get()}}, status_code=status, headers=headers)


def _subgraph_ids(sub: dict[str, Any] | None) -> dict[str, list[str]]:
    ts = (sub or {}).get("triples", [])
    return {"node_ids": sorted({x for t in ts for x in (t.get("head"), t.get("tail")) if x}),
            "edge_ids": sorted({t["edge_id"] for t in ts if t.get("edge_id")})}


def build_services(settings: Settings) -> Services:
    from src.graph.demo import build_local_services
    return build_local_services(settings)


def create_app(services: Services | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or (services.settings if services else get_settings())
    configure_logging(settings.log_level)
    auth = Auth(settings)                       # raises on a malformed API_KEYS: fail at startup, not on first request
    started = time.time()
    config_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "services", None) is None:
            app.state.services = await asyncio.to_thread(build_services, settings)
            _prepare(app)
        log.info("api started", extra={"version": VERSION, "backend": settings.backend, "llm_mode": settings.llm_mode,
                                       "auth_keys": len(auth.keys)})
        yield
        obs = getattr(app.state.services, "observability", None)
        if obs is not None:   # let queued traces reach Cosmos / App Insights before the replica stops
            await asyncio.to_thread(obs.flush, 5.0)

    app = FastAPI(title="Healthcare Graph RAG", version=VERSION, lifespan=lifespan)
    app.state.services = services

    def _prepare(a: FastAPI) -> None:
        sv: Services = a.state.services
        a.state.graph = compile_graph(sv)
        a.state.dag = export_dag(a.state.graph)

    if services is not None:
        _prepare(app)

    def sv_() -> Services:
        sv = app.state.services
        if sv is None:
            raise HTTPException(503, "service is starting")
        return sv

    # ------------------------------------------------------------------ middleware
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
                       allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"], allow_headers=["X-API-Key", "Content-Type", "X-Request-ID"],
                       expose_headers=["X-Request-ID", "X-RateLimit-Remaining", "Retry-After"], max_age=600)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("X-Request-ID", "")
        rid = rid if RID_RE.match(rid) else uuid.uuid4().hex
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            if hasattr(request.state, "rate_remaining"):
                response.headers["X-RateLimit-Remaining"] = str(request.state.rate_remaining)
            return response
        finally:
            p = getattr(request.state, "principal", None)
            log.info("request", extra={"method": request.method, "path": request.url.path, "status": status,
                                       "duration_ms": round((time.perf_counter() - t0) * 1000, 2), "key": p.name if p else None})
            request_id_var.reset(token)

    # ------------------------------------------------------------------ errors (never echo request bodies: queries may hold PHI)
    @app.exception_handler(StarletteHTTPException)
    async def http_exc(_: Request, exc: StarletteHTTPException):
        return _err(exc.status_code, {401: "unauthorized", 403: "forbidden", 404: "not_found", 429: "rate_limited"}.get(exc.status_code, "error"),
                    str(exc.detail), getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def validation_exc(_: Request, exc: RequestValidationError):
        msg = "; ".join(f"{'.'.join(str(x) for x in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors())
        return _err(422, "validation_error", msg[:500])

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("unhandled error", extra={"error": type(exc).__name__})
        return _err(500, "internal_error", "internal server error")

    # ------------------------------------------------------------------ routes
    @app.get("/health")
    async def health():
        sv = app.state.services
        checks: dict[str, bool] = {"index": bool(sv and sv.retriever.state.tenants())}
        if sv and sv.cache is not None:
            try:
                checks["cache"] = bool(await asyncio.to_thread(sv.cache.r.ping))
            except Exception:
                checks["cache"] = False
        ok = all(checks.values())
        return JSONResponse({"status": "ok" if ok else "degraded", "version": VERSION, "uptime_s": round(time.time() - started, 1),
                             "backend": settings.backend, "llm_mode": settings.llm_mode, "checks": checks,
                             "circuit_state": getattr(getattr(sv, "sre", None), "circuit_state", "closed") if sv else "unknown"},
                            status_code=200 if ok else 503)

    @app.post("/query", response_model=QueryResponse)
    async def query(body: QueryRequest, response: Response, p: Principal = Depends(auth)):
        sv = sv_()
        require_tenant(p, body.tenant_id)
        if body.tenant_id not in sv.retriever.state.tenants():
            raise HTTPException(404, "unknown tenant")
        try:
            st = await asyncio.wait_for(run_query(sv, body.query, body.tenant_id, body.max_hops, graph=app.state.graph),
                                        timeout=sv.settings.request_timeout_s)
        except asyncio.TimeoutError:
            raise HTTPException(504, "query timed out") from None
        m = st.get("metrics", {})
        if st.get("status") == "degraded":   # retrieval / LLM outage: surface it to clients, LBs and load tests instead of a 200
            response.status_code = 503
        # cheap, body-free signals for load tests / proxies: SRE state, hops actually used (< requested => throttled), cache outcome
        response.headers["X-SRE-State"] = str(st.get("circuit_state", "closed"))
        response.headers["X-Max-Hops"] = str(st.get("hops", ""))
        response.headers["X-Cache"] = "HIT" if st.get("cache_hit") else "MISS"
        return QueryResponse(
            request_id=request_id_var.get(), status=st.get("status", "unknown"), answer=st.get("answer", ""),
            citations=st.get("citations") or [], faithfulness=st.get("faithfulness"), hops=st["hops"], retries=st["retries"],
            circuit_state=st.get("circuit_state", "closed"), guard_category=(st.get("guard_verdict") or {}).get("category"),
            seed_entities=st.get("seed_entities") or [], trace=list(st.get("trace") or []), subgraph=_subgraph_ids(st.get("subgraph")),
            metrics={"latency_ms": m.get("latency_ms", 0.0), "stage_ms": m.get("node_ms", {}), "cache_hit": bool(st.get("cache_hit")),
                     "cache_similarity": m.get("cache_similarity"), "model": m.get("model"), "fallback_used": m.get("fallback_used"),
                     "tokens": {"baseline": m.get("tokens_baseline"), "sent": m.get("tokens_context"),
                                "reduction_pct": m.get("token_reduction_pct"), "context_before_prune": m.get("tokens_before"),
                                "context_after_prune": m.get("tokens_after")}})

    @app.get("/config", response_model=ConfigResponse)
    async def get_config(p: Principal = Depends(auth)):
        return ConfigResponse(hyperparameters=sv_().settings.hyperparameters())

    @app.patch("/config", response_model=ConfigResponse)
    async def patch_config(body: ConfigPatch, p: Principal = Depends(auth)):
        require_admin(p)
        sv = sv_()
        changes = body.model_dump(exclude_none=True)
        if not changes:
            raise HTTPException(422, "provide at least one hyperparameter")
        async with config_lock:
            cur = sv.settings
            try:  # run the full Settings validation (range checks + chunk_overlap < chunk_size) before touching live state
                Settings.model_validate({**{k: getattr(cur, k) for k in HYPERPARAMETER_FIELDS}, **changes})
            except ValueError as e:
                raise HTTPException(422, "; ".join(x["msg"] for x in e.errors()) if hasattr(e, "errors") else str(e)) from None
            old = {k: getattr(cur, k) for k in changes}
            targets = {id(t): t for t in (cur, sv.retriever.settings, getattr(sv.cache, "_settings", None)) if t is not None}.values()
            for t in targets:
                for k, v in changes.items():
                    setattr(t, k, v)
            if "synthesis_temperature" in changes:
                sv.llm = get_llm(cur)           # live models bake the temperature in at construction
        log.warning("config changed", extra={"by": p.name, "old": old, "new": changes})
        return ConfigResponse(hyperparameters=cur.hyperparameters(), changed=changes, requires_reindex=sorted(REINDEX_FIELDS & set(changes)))

    @app.get("/graph/{tenant_id}")
    async def graph(tenant_id: str, limit_nodes: int = Query(300, ge=1, le=2000), p: Principal = Depends(auth)):
        if not TENANT_RE.match(tenant_id):
            raise HTTPException(422, "invalid tenant_id")
        require_tenant(p, tenant_id)
        sv = sv_()
        if tenant_id not in sv.retriever.state.tenants():
            raise HTTPException(404, "unknown tenant")

        def build() -> dict[str, Any]:
            g = sv.retriever.state.graph
            deg = g.degree(tenant_id)
            nodes = sorted(g.nodes(tenant_id), key=lambda n: (-deg.get(n.node_id, 0), n.node_id))
            keep = nodes[:limit_nodes]
            ids = {n.node_id for n in keep}
            edges = [e for e in g.edges(tenant_id) if e.head in ids and e.tail in ids]
            return {"tenant_id": tenant_id, "total_nodes": len(nodes), "total_edges": len(g.edges(tenant_id)),
                    "truncated": len(nodes) > limit_nodes,
                    "nodes": [{"id": n.node_id, "name": n.name, "type": n.type, "description": n.description[:240], "degree": deg.get(n.node_id, 0),
                               "codes": n.codes, "chunk_ids": n.chunk_ids[:10]} for n in keep],
                    "edges": [{"id": e.edge_id, "source": e.head, "target": e.tail, "relation": e.relation, "weight": e.weight,
                               "evidence_chunks": len(e.provenance), "provenance": e.provenance[:10]} for e in edges]}
        return await asyncio.to_thread(build)

    @app.get("/graph/{tenant_id}/chunk/{chunk_id}")
    async def graph_chunk(tenant_id: str, chunk_id: str, p: Principal = Depends(auth)):
        """Source chunk behind a node/edge (provenance drill-down in the UI). Text is PHI-scrubbed before it leaves the API."""
        if not TENANT_RE.match(tenant_id):
            raise HTTPException(422, "invalid tenant_id")
        require_tenant(p, tenant_id)
        c = sv_().retriever.state.chunks.get(tenant_id, {}).get(chunk_id)
        if c is None:
            raise HTTPException(404, "unknown chunk")
        from src.tools.phi import scrub_phi
        return {"chunk_id": c.chunk_id, "doc_id": c.doc_id, "section": c.section_header, "text": scrub_phi(c.text[:1500]).redacted_text}

    @app.get("/me")
    async def me(p: Principal = Depends(auth)):
        known = sv_().retriever.state.tenants()
        return {"name": p.name, "role": p.role, "tenants": [t for t in known if p.can_access(t)], "chaos_enabled": sv_().settings.chaos_enabled}

    @app.get("/kpi")
    async def kpi(tenant_id: str, p: Principal = Depends(auth)):
        _tenant_guard(p, tenant_id)
        sv = sv_()
        summary = await telemetry_summary(tenant_id, "1h", p)
        series = (await asyncio.to_thread(repo_of(sv).query_metrics, tenant_id, "latency_ms", "1h"))["points"]
        return {"tenant_id": tenant_id, "latency_series": [{"ts": x["ts"], "value": x["value"], "cache_hit": bool(x.get("tags", {}).get("cache_hit"))} for x in series],
                "kpis": build_kpis(summary, getattr(app.state, "last_redteam", None)),
                "hyperparameters": sv.settings.hyperparameters()}

    @app.get("/workflow/dag")
    async def workflow_dag(p: Principal = Depends(auth)):
        sv_()
        return app.state.dag

    def repo_of(sv: Services):
        repo = getattr(sv.telemetry, "repo", None)
        if repo is None:
            raise HTTPException(503, "telemetry store is not configured")
        return repo

    def _tenant_guard(p: Principal, tenant_id: str) -> None:
        if not TENANT_RE.match(tenant_id):
            raise HTTPException(422, "invalid tenant_id")
        require_tenant(p, tenant_id)

    @app.get("/telemetry/summary")
    async def telemetry_summary(tenant_id: str, window: str = "1h", p: Principal = Depends(auth)):
        _tenant_guard(p, tenant_id)
        if not WINDOW_RE.match(window):
            raise HTTPException(422, "window must look like 15m, 1h, 7d")
        sv = sv_()
        repo = repo_of(sv)

        def collect() -> dict[str, Any]:
            return {m: repo.query_metrics(tenant_id, m, window)["stats"] for m in TELEMETRY_METRICS}
        metrics = await asyncio.to_thread(collect)
        ledger = sv.ledger.snapshot()
        return {"tenant_id": tenant_id, "window": window, "metrics": metrics,
                "cache": sv.cache.stats(tenant_id) if sv.cache else None,
                "token_ledger": {**{k: ledger[k] for k in ("cumulative_reduction_pct", "rolling_avg_pct", "queries", "cache_hits")},
                                 "tenant": ledger["by_tenant"].get(tenant_id)},
                "rolling": sv.observability.rolling(tenant_id), "observability": sv.observability.stats(),
                "hyperparameters": sv.settings.hyperparameters()}

    @app.get("/incidents")
    async def incidents(tenant_id: str, severity: str | None = None, since: str | None = None, limit: int = Query(50, ge=1, le=200),
                        p: Principal = Depends(auth)):
        _tenant_guard(p, tenant_id)
        repo = repo_of(sv_())
        try:
            return await asyncio.to_thread(repo.list_incidents, tenant_id, severity, since, limit)
        except ValueError as e:
            raise HTTPException(422, str(e)) from None

    # ------------------------------------------------------------------ SRE agent / chaos
    def sre_of(sv: Services):
        sre = sv.sre
        if not hasattr(sre, "status"):
            raise HTTPException(503, "SRE agent is not configured")
        return sre

    @app.get("/sre/status")
    async def sre_status(p: Principal = Depends(auth)):
        return sre_of(sv_()).status()

    @app.post("/sre/chaos")
    async def sre_chaos(body: ChaosRequest, p: Principal = Depends(auth)):
        """Inject latency / HTTP 429s into retrieval and the LLM to demo the circuit breaker."""
        require_admin(p)
        sre = sre_of(sv_())
        try:
            snap = sre.chaos.configure(**body.model_dump(exclude_none=True))
        except PermissionError as e:
            raise HTTPException(403, str(e)) from None
        log.warning("chaos injected", extra={"by": p.name, "chaos": snap})
        return {"chaos": snap}

    @app.delete("/sre/chaos")
    async def sre_chaos_clear(p: Principal = Depends(auth)):
        require_admin(p)
        return {"chaos": sre_of(sv_()).chaos.clear()}

    @app.post("/sre/reset")
    async def sre_reset(p: Principal = Depends(auth)):
        """Operator override: close the circuit and clear the rolling window."""
        require_admin(p)
        sre = sre_of(sv_())
        sre.reset()
        return sre.status()

    @app.get("/rca/latest", response_class=PlainTextResponse)
    async def rca_latest(p: Principal = Depends(auth)):
        require_admin(p)   # RCA reports can span tenants
        if not RCA_PATH.exists():
            raise HTTPException(404, "no RCA report has been generated yet")
        return PlainTextResponse(await asyncio.to_thread(RCA_PATH.read_text), media_type="text/markdown")

    @app.post("/redteam/run")
    async def redteam_run(body: RedTeamRequest, p: Principal = Depends(auth)):
        require_admin(p)
        sv = sv_()
        if body.tenant_id not in sv.retriever.state.tenants():
            raise HTTPException(404, "unknown tenant")
        from src.agents.red_team_batch import run_batch
        out = await run_batch(sv, body.tenant_id)
        app.state.last_redteam = out["metrics"]
        return out

    # ------------------------------------------------------------------ single-page UI (static, no build step; API calls still need X-API-Key)
    ui_dir = Path(__file__).resolve().parents[1] / "ui"
    app.mount("/ui", StaticFiles(directory=ui_dir), name="ui")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(ui_dir / "index.html", headers={"Cache-Control": "no-cache"})

    return app


app = create_app()
