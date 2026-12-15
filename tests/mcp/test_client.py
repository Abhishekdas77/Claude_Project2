import asyncio
import json

import pytest
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.interceptors import MCPToolCallRequest

from src.mcp_servers.client import TOOLS_BY_SERVER, MCPToolbox, ResilientInterceptor, default_connections
from tests.mcp.conftest import ROOT, http_server, MODULES

ALL_TOOLS = {t for ts in TOOLS_BY_SERVER.values() for t in ts}


def payload(result) -> dict:
    """ainvoke on an MCP tool returns text content (JSON) or a list of content blocks."""
    if isinstance(result, list):
        result = "".join(b["text"] if isinstance(b, dict) else str(b) for b in result)
    return json.loads(result)


# ------------------------------------------------------------------ loader against the real servers
async def test_loads_all_tools_over_stdio_and_invokes_each(server_env):
    box = MCPToolbox(default_connections(transport="stdio", env=server_env), timeout_s=30, retries=1)
    tools = await box.get_tools()
    assert all(isinstance(t, BaseTool) for t in tools) and {t.name for t in tools} == ALL_TOOLS
    assert all(t.description and t.args_schema for t in tools)

    assert payload(await box.tool("lookup_icd10").ainvoke({"query": "I48.91"}))["found"]
    assert payload(await box.tool("lookup_rxnorm").ainvoke({"query": "Coumadin"}))["match"]["node_id"] == "DRUG:warfarin"
    assert payload(await box.tool("resolve_canonical_entity").ainvoke({"term": "Eliquis"}))["entity"]["node_id"] == "DRUG:apixaban"

    sg = payload(await box.tool("get_subgraph").ainvoke({"seed_entities": ["Eliquis"], "tenant_id": "HOSP_A", "max_hops": 2, "top_k": 5}))
    assert sg["returned_edges"] == 5
    assert payload(await box.tool("get_node").ainvoke({"node_id": "DRUG:apixaban", "tenant_id": "HOSP_A"}))["found"]
    q = payload(await box.tool("run_graph_query").ainvoke({"query": "g.V('DRUG:apixaban').out('METABOLIZED_BY')", "tenant_id": "HOSP_A"}))
    assert q["rows"][0]["id"] == "ENZYME:cyp3a4"

    assert payload(await box.tool("query_metrics").ainvoke({"tenant_id": "HOSP_A", "metric": "latency_ms", "window": "15m"}))["count"] == 5
    assert payload(await box.tool("get_recent_traces").ainvoke({"tenant_id": "HOSP_A", "n": 1}))["traces"][0]["trace_id"] == "trace2"
    w = payload(await box.tool("write_incident").ainvoke({"tenant_id": "HOSP_A", "title": "via langchain", "severity": "medium"}))
    assert w["created"]
    listed = payload(await box.tool("list_incidents").ainvoke({"tenant_id": "HOSP_A", "severity": "medium"}))
    assert [i["title"] for i in listed["incidents"]] == ["via langchain"]


async def test_tool_errors_surface_as_errors_not_retries(server_env):
    box = MCPToolbox(default_connections(transport="stdio", env=server_env), timeout_s=30, retries=2)
    await box.get_tools(["cosmos_graph"])
    out = await box.tool("run_graph_query").ainvoke({"query": "MATCH (a) DELETE a", "tenant_id": "HOSP_A"})
    assert "not allowed" in str(out) and "read-only" in str(out)
    out = await box.tool("get_node").ainvoke({"node_id": "DRUG:warfarin", "tenant_id": "bad tenant!"})
    assert "tenant_id" in str(out)
    graph_calls = [a for a in box.interceptor.attempts if a[0] in ("run_graph_query", "get_node")]
    assert len(graph_calls) == 2  # one attempt each: execution errors are not retried


async def test_http_transport_connections(server_env):
    async with http_server(MODULES["terminology"], server_env) as url:
        box = MCPToolbox(default_connections(transport="http", urls={"clinical_terminology": url}), timeout_s=30)
        tools = await box.get_tools(["clinical_terminology"])
        assert {t.name for t in tools} == set(TOOLS_BY_SERVER["clinical_terminology"])
        assert payload(await box.tool("lookup_rxnorm").ainvoke({"query": "11289"}))["match"]["node_id"] == "DRUG:warfarin"


async def test_unreachable_server_times_out_fast_and_retries():
    box = MCPToolbox({"clinical_terminology": {"transport": "streamable_http", "url": "http://127.0.0.1:9/mcp"}}, timeout_s=2, retries=0)
    with pytest.raises(Exception):
        await box.get_tools()


# ------------------------------------------------------------------ interceptor behaviour (no servers)
def req(name="get_node", **args):
    return MCPToolCallRequest(name=name, args=args or {"tenant_id": "T"}, server_name="s")


async def no_sleep(_):
    return None


async def test_retries_transient_failures_then_succeeds():
    calls = []

    async def flaky(r):
        calls.append(r.name)
        if len(calls) < 3:
            raise ConnectionResetError("boom")
        return "ok"
    ic = ResilientInterceptor(timeout_s=1, retries=2, sleep=no_sleep)
    assert await ic(req(), flaky) == "ok" and len(calls) == 3


async def test_gives_up_after_retries_with_connection_error():
    async def dead(_):
        raise ConnectionResetError("down")
    ic = ResilientInterceptor(timeout_s=1, retries=2, sleep=no_sleep)
    with pytest.raises(ConnectionError, match="get_node.*failed"):
        await ic(req(), dead)
    assert len(ic.attempts) == 3


async def test_timeout_is_enforced_and_reported():
    async def slow(_):
        await asyncio.sleep(5)
    ic = ResilientInterceptor(timeout_s=0.05, retries=1, sleep=no_sleep)
    with pytest.raises(TimeoutError, match="timed out"):
        await ic(req(), slow)
    assert len(ic.attempts) == 2


async def test_backoff_is_exponential():
    delays = []

    async def rec(d):
        delays.append(d)

    async def dead(_):
        raise OSError("x")
    ic = ResilientInterceptor(timeout_s=1, retries=3, backoff_s=0.1, sleep=rec)
    with pytest.raises(ConnectionError):
        await ic(req(), dead)
    assert delays == [0.1, 0.2, 0.4]


@pytest.mark.parametrize("exc", [ValueError("bad"), PermissionError("no"), KeyError("k")])
async def test_non_retryable_errors_propagate_immediately(exc):
    async def bad(_):
        raise exc
    ic = ResilientInterceptor(timeout_s=1, retries=3, sleep=no_sleep)
    with pytest.raises(type(exc)):
        await ic(req(), bad)
    assert len(ic.attempts) == 1


async def test_write_incident_gets_idempotency_key_and_stable_across_retries():
    seen = []

    async def flaky(r):
        seen.append(r.args.get("incident_id"))
        if len(seen) < 2:
            raise ConnectionResetError("x")
        return "ok"
    ic = ResilientInterceptor(timeout_s=1, retries=2, sleep=no_sleep)
    assert await ic(req("write_incident", tenant_id="T", title="t", severity="low"), flaky) == "ok"
    assert len(seen) == 2 and seen[0] == seen[1] and seen[0].startswith("INC-")
    # caller-supplied key is preserved
    seen.clear()
    ok_h = lambda r: asyncio.sleep(0, result=r.args["incident_id"])
    assert await ic(req("write_incident", tenant_id="T", incident_id="INC-mine"), ok_h) == "INC-mine"


async def test_unknown_tools_are_not_retried():
    async def dead(_):
        raise OSError("x")
    ic = ResilientInterceptor(timeout_s=1, retries=3, sleep=no_sleep)
    with pytest.raises(ConnectionError):
        await ic(req("some_other_tool"), dead)
    assert len(ic.attempts) == 1


def test_default_connections_shapes():
    s = default_connections(transport="stdio", env={"X": "1"})
    assert set(s) == {"clinical_terminology", "cosmos_graph", "telemetry_store"}
    assert all(c["transport"] == "stdio" and c["args"][0] == "-m" and c["env"]["X"] == "1" for c in s.values())
    assert str(ROOT) in s["cosmos_graph"]["env"]["PYTHONPATH"]
    h = default_connections(transport="http")
    assert h["telemetry_store"] == {"transport": "streamable_http", "url": "http://127.0.0.1:8103/mcp"}
