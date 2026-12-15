import datetime as dt

import pytest

from src.mcp_servers.telemetry_store import TelemetryRepo, parse_since, parse_window
from src.storage.cosmos import InMemoryDocumentStore
from tests.mcp.helpers import err, ok, open_session

MOD = "src.mcp_servers.telemetry_store"


@pytest.mark.parametrize("kind", ["stdio", "http"])
async def test_every_tool_over_transport(kind, server_env):
    async with open_session(kind, MOD, server_env) as s:
        assert {t.name for t in (await s.list_tools()).tools} == {"query_metrics", "list_incidents", "get_recent_traces", "write_incident"}

        m = await ok(s, "query_metrics", tenant_id="HOSP_A", metric="latency_ms", window="15m")
        assert m["count"] == 5 and m["stats"]["max"] == 1000 and m["stats"]["min"] == 100 and m["stats"]["last"] == 1000
        assert m["stats"]["p50"] == 300 and m["stats"]["p95"] == pytest.approx(880)
        assert (await ok(s, "query_metrics", tenant_id="HOSP_A", metric="latency_ms", window="1d"))["count"] == 6
        assert (await ok(s, "query_metrics", tenant_id="HOSP_A", metric="nothing_here"))["stats"] is None

        inc = await ok(s, "list_incidents", tenant_id="HOSP_A")
        assert [i["id"] for i in inc["incidents"]] == ["INC-seed-high", "INC-seed-low"]            # newest first
        assert [i["id"] for i in (await ok(s, "list_incidents", tenant_id="HOSP_A", severity="high"))["incidents"]] == ["INC-seed-high"]
        assert [i["id"] for i in (await ok(s, "list_incidents", tenant_id="HOSP_A", since="24h"))["incidents"]] == ["INC-seed-high"]

        tr = await ok(s, "get_recent_traces", tenant_id="HOSP_A", n=2)
        assert [t["trace_id"] for t in tr["traces"]] == ["trace2", "trace1"]

        w = await ok(s, "write_incident", tenant_id="HOSP_A", title="Circuit breaker open", severity="critical",
                     description="max_hops throttled to 1", source="sre", labels=["circuit-breaker"])
        assert w["created"] and w["incident"]["status"] == "open" and w["incident"]["id"].startswith("INC-")
        ids = [i["id"] for i in (await ok(s, "list_incidents", tenant_id="HOSP_A", severity="critical"))["incidents"]]
        assert ids == [w["incident"]["id"]]


async def test_write_incident_is_idempotent_and_persisted(server_env):
    async with open_session("stdio", MOD, server_env) as s:
        a = await ok(s, "write_incident", tenant_id="HOSP_C", title="t", severity="low", incident_id="INC-idem-1")
        b = await ok(s, "write_incident", tenant_id="HOSP_C", title="t2", severity="high", incident_id="INC-idem-1")
        assert a["created"] and not b["created"] and a["incident"]["ts"] == b["incident"]["ts"]
        listed = (await ok(s, "list_incidents", tenant_id="HOSP_C"))["incidents"]
        assert len(listed) == 1 and listed[0]["title"] == "t2" and listed[0]["status"] == "open"
    # survives the server process: a fresh store reading the same files sees it
    fresh = InMemoryDocumentStore(persist_dir=f"{server_env['LOCAL_DATA_DIR']}/cosmos")
    assert fresh.get("incidents", "INC-idem-1", "HOSP_C")["severity"] == "high"
    assert fresh.get("incidents", "INC-idem-1", "HOSP_A") is None


async def test_tenant_isolation_and_validation(server_env):
    async with open_session("stdio", MOD, server_env) as s:
        assert (await ok(s, "query_metrics", tenant_id="HOSP_B", metric="latency_ms", window="1d"))["stats"]["max"] == 7
        assert {i["id"] for i in (await ok(s, "list_incidents", tenant_id="HOSP_B"))["incidents"]} == {"INC-seed-b"}
        assert [t["trace_id"] for t in (await ok(s, "get_recent_traces", tenant_id="HOSP_B"))["traces"]] == ["traceB"]
        assert (await ok(s, "list_incidents", tenant_id="HOSP_Z"))["total"] == 0
        assert "tenant_id" in await err(s, "query_metrics", tenant_id="../etc", metric="latency_ms")
        assert "tenant_id" in await err(s, "get_recent_traces", tenant_id="")
        assert "window" in await err(s, "query_metrics", tenant_id="HOSP_A", metric="latency_ms", window="forever")
        assert "metric" in await err(s, "query_metrics", tenant_id="HOSP_A", metric="Bad Metric!")
        assert "since" in await err(s, "list_incidents", tenant_id="HOSP_A", since="yesterday-ish")
        assert await err(s, "write_incident", tenant_id="HOSP_A", title="x", severity="catastrophic")
        assert "incident_id" in await err(s, "write_incident", tenant_id="HOSP_A", title="x", severity="low", incident_id="a b")


async def test_allowlist_blocks_other_tenants(server_env):
    async with open_session("stdio", MOD, {**server_env, "MCP_ALLOWED_TENANTS": "HOSP_A"}) as s:
        assert (await ok(s, "list_incidents", tenant_id="HOSP_A"))["total"] == 2
        assert "not permitted" in await err(s, "list_incidents", tenant_id="HOSP_B")


def test_time_parsing():
    now = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
    assert parse_window("90s") == 90 and parse_window("2h") == 7200 and parse_window("7d") == 604800
    for bad in ("", "0m", "31d", "abc", "5"):
        with pytest.raises(ValueError):
            parse_window(bad)
    assert parse_since("24h", now) == now - dt.timedelta(hours=24)
    assert parse_since("2025-12-31T00:00:00Z", now) == dt.datetime(2025, 12, 31, tzinfo=dt.timezone.utc)
    with pytest.raises(ValueError):
        parse_since("whenever", now)


def test_repo_metric_window_boundary():
    clock = [dt.datetime(2026, 1, 1, 12, tzinfo=dt.timezone.utc)]
    repo = TelemetryRepo(InMemoryDocumentStore(), clock=lambda: clock[0])
    repo.write_metric("T1", "faithfulness", 0.9, clock[0] - dt.timedelta(minutes=20))
    repo.write_metric("T1", "faithfulness", 0.97, clock[0] - dt.timedelta(minutes=5))
    assert repo.query_metrics("T1", "faithfulness", "15m")["count"] == 1
    assert repo.query_metrics("T1", "faithfulness", "30m")["count"] == 2
    assert repo.query_metrics("T2", "faithfulness", "30m")["count"] == 0
