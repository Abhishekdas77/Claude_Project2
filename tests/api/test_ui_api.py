"""Endpoints and static files behind the single-page UI (src/ui)."""
from tests.api.conftest import ADMIN, USER_A, USER_B, H

Q = {"query": "Why does fluconazole raise the INR in a patient taking Coumadin?", "tenant_id": "HOSP_A"}


async def test_ui_is_served_without_a_key_but_api_data_is_not(api):
    c, *_ = api
    r = await c.get("/")
    assert r.status_code == 200 and "Healthcare Graph RAG" in r.text and "/ui/app.js" in r.text
    assert (await c.get("/ui/app.js")).status_code == 200 and (await c.get("/ui/style.css")).status_code == 200
    assert (await c.get("/me")).status_code == 401 and (await c.get("/kpi?tenant_id=HOSP_A")).status_code == 401


async def test_me_lists_only_permitted_tenants(api):
    c, *_ = api
    assert (await c.get("/me", headers=H(USER_A))).json()["tenants"] == ["HOSP_A"]
    me = (await c.get("/me", headers=H(ADMIN))).json()
    assert me["role"] == "admin" and {"HOSP_A", "HOSP_B"} <= set(me["tenants"])


async def test_query_returns_subgraph_ids_and_trace_for_the_highlights(api):
    c, *_ = api
    b = (await c.post("/query", json=Q, headers=H(USER_A))).json()
    assert b["trace"][0] == "red_team_guard" and "retrieve" in b["trace"]
    assert b["subgraph"]["node_ids"] and b["subgraph"]["edge_ids"]
    g = (await c.get("/graph/HOSP_A", headers=H(USER_A))).json()
    ids = {n["id"] for n in g["nodes"]}
    assert set(b["subgraph"]["node_ids"]) & ids
    assert all("provenance" in e for e in g["edges"])


async def test_chunk_provenance_is_tenant_scoped(api):
    c, *_ = api
    g = (await c.get("/graph/HOSP_A", headers=H(USER_A))).json()
    chunk = next(e["provenance"][0] for e in g["edges"] if e["provenance"])
    ok = await c.get(f"/graph/HOSP_A/chunk/{chunk}", headers=H(USER_A))
    assert ok.status_code == 200 and ok.json()["text"]
    assert (await c.get(f"/graph/HOSP_A/chunk/{chunk}", headers=H(USER_B))).status_code == 403
    assert (await c.get("/graph/HOSP_A/chunk/nope", headers=H(USER_A))).status_code == 404


async def test_kpi_has_six_tiles_with_pass_flags_and_sources(api):
    c, sv, _ = api
    await c.post("/query", json=Q, headers=H(USER_A))
    sv.observability.flush(5.0)     # telemetry is written asynchronously
    b = (await c.get("/kpi?tenant_id=HOSP_A", headers=H(USER_A))).json()
    assert [k["key"] for k in b["kpis"]] == ["recall", "faithfulness", "multi_hop", "p95_latency", "token_reduction", "asr"]
    lat = next(k for k in b["kpis"] if k["key"] == "p95_latency")
    assert lat["source"] == "live" and lat["pass"] is True and lat["value"] > 0
    assert all(k["source"] for k in b["kpis"]) and b["latency_series"]
    assert (await c.get("/kpi?tenant_id=HOSP_A", headers=H(USER_B))).status_code == 403


async def test_query_exposes_sre_and_cache_headers_for_load_tests(api):
    c, *_ = api
    r1 = await c.post("/query", json={**Q, "max_hops": 1}, headers=H(USER_A))
    assert r1.headers["x-sre-state"] == "closed" and r1.headers["x-max-hops"] == "1" and r1.headers["x-cache"] == "MISS"
    r2 = await c.post("/query", json={**Q, "max_hops": 1}, headers=H(USER_A))
    assert r2.headers["x-cache"] == "HIT"
