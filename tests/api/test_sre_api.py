import httpx

from src.api.main import create_app
from src.graph.services import RepoTelemetrySink, Services
from src.mcp_servers.telemetry_store import TelemetryRepo
from src.pipelines.index import HybridRetriever
from src.storage.cosmos import InMemoryDocumentStore
from tests.api.conftest import ADMIN, H, USER_A, make_settings  # noqa: F401
from tests.index.conftest import corpus_state, embedder  # noqa: F401

Q = {"tenant_id": "HOSP_A", "query": "Why does fluconazole raise the INR in a patient taking Coumadin?", "max_hops": 3}


def client(corpus_state, **kw):  # noqa: F811
    state, _, emb = corpus_state
    s = make_settings(sre_min_samples=2, sre_p95_warn_ms=100.0, sre_p95_open_ms=100000.0, **kw)
    repo = TelemetryRepo(InMemoryDocumentStore())
    sv = Services.build(HybridRetriever(state, emb, settings=s), s, telemetry=RepoTelemetrySink(repo), cache=False)
    app = create_app(services=sv, settings=s)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test"), sv


async def test_chaos_endpoint_is_admin_only_and_off_by_default(corpus_state):  # noqa: F811
    c, sv = client(corpus_state)
    assert (await c.post("/sre/chaos", json={"latency_ms": 10}, headers=H(USER_A))).status_code == 403   # not admin
    r = await c.post("/sre/chaos", json={"latency_ms": 10}, headers=H(ADMIN))
    assert r.status_code == 403 and "CHAOS_ENABLED" in r.text                                          # disabled
    assert (await c.post("/sre/chaos", json={"latency_ms": 10}, headers={})).status_code == 401


async def test_chaos_demo_over_http_throttles_then_reset(corpus_state):  # noqa: F811
    c, sv = client(corpus_state, chaos_enabled=True)
    assert (await c.post("/sre/chaos", json={"latency_ms": 150}, headers=H(ADMIN))).json()["chaos"]["latency_ms"] == 150
    assert (await c.post("/sre/chaos", json={"llm_429_rate": 2}, headers=H(ADMIN))).status_code == 422
    for _ in range(2):
        r = await c.post("/query", json=Q, headers=H(USER_A))
        assert r.status_code == 200 and r.json()["hops"] == 3
    st = (await c.get("/sre/status", headers=H(USER_A))).json()
    assert st["mode"] == "throttled" and st["state"] == "closed" and st["chaos"]["latency_ms"] == 150
    r = (await c.post("/query", json=Q, headers=H(USER_A))).json()
    assert r["hops"] == 1 and r["circuit_state"] == "closed"                                           # 3 -> 1 under load
    assert (await c.get("/health")).json()["circuit_state"] == "closed"
    assert (await c.delete("/sre/chaos", headers=H(ADMIN))).json()["chaos"]["latency_ms"] == 0
    assert (await c.post("/sre/reset", headers=H(ADMIN))).json()["mode"] == "normal"
    assert (await c.post("/sre/reset", headers=H(USER_A))).status_code == 403
    assert sv.observability.flush()
    t = (await c.get("/telemetry/summary?tenant_id=HOSP_A", headers=H(USER_A))).json()
    assert t["rolling"]["faithfulness"] == 1.0 and t["observability"]["written"] >= 3
