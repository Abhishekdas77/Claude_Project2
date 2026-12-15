"""RCA agent: evidence from the telemetry store, ranked hypotheses, report writing, files, event-driven trigger."""
import json
import logging
import time
from pathlib import Path

import pytest

from src.agents.rca_agent import (MCPTelemetryReader, RCAAgent, analyse, classify, hypothesize, render_template, validate_report)
from src.graph.llm import LLMResponse
from src.graph.workflow import run_query
from src.mcp_servers.client import MCPToolbox, default_connections
from tests.agents.conftest import make_settings
from tests.agents.test_sre_agent import Q, T, go
from tests.mcp.conftest import free_port, seeded_dir, server_env  # noqa: F401  (fixtures)

SECTIONS = ["Timeline", "Impact", "Root cause", "Evidence", "Contributing factors", "Remediation", "Prevention"]


def rca_for(sv, tmp_path, **kw):
    s = sv.settings
    s.rca_dir, s.rca_latest_path = str(tmp_path / "rca"), str(tmp_path / "RCA_report.md")
    return RCAAgent(s, services=sv, **kw)


def trigger(tenants=(T,)):
    return {"alert": {"seq": 7, "ts": time.time(), "title": "SRE: circuit OPEN - serving cached/degraded responses", "severity": "critical",
                      "state": "open", "kind": "transition", "reasons": ["cosmos_429_rate=1.00"]}, "tenants": list(tenants)}


def trace_ids(repo, tenant=T):
    return {t["trace_id"] for t in repo.recent_traces(tenant, 100)["traces"]}


def sec(md, name):
    return name.lower() in md.lower()


# ------------------------------------------------------------------ query plans (retriever)
def test_retriever_logs_a_query_plan(make_services, caplog):
    caplog.set_level(logging.INFO, logger="healthcare_rag.query_plan")
    r = make_services()[0].retriever.retrieve_from_seeds(T, ["DRUG:fluconazole", "DRUG:warfarin"], 2, 15, query="x")
    p = r.plan
    assert p["max_hops"] == 2 and [s["seed"] for s in p["per_seed"]] == r.seeds and p["candidate_edges"] >= p["kept_edges"] > 0
    ps = p["per_seed"][0]
    assert ps["nodes_by_depth"]["0"] == 1 and ps["edges"] == sum(ps["edges_by_hop"].values()) and ps["traverse_ms"] >= 0 and p["total_ms"] > 0
    line = next(json.loads(r.message) for r in caplog.records if r.name == "healthcare_rag.query_plan")
    assert line["event"] == "query_plan" and line["tenant_id"] == T


async def test_trace_carries_an_anonymised_query_plan(make_services):
    sv, _, repo = make_services()
    await run_query(sv, Q[0], T)
    assert sv.observability.flush()
    tr = repo.recent_traces(T, 1)["traces"][0]
    plan = tr["query_plan"]
    assert plan["candidate_edges"] > 0 and plan["seed_count"] == 2 and plan["per_seed"][0]["seed"].startswith("DRUG#")
    assert "fluconazole" not in json.dumps(tr).lower()


# ------------------------------------------------------------------ diagnosis on real incidents
async def test_cosmos_429_storm_is_diagnosed_and_report_saved(make_services, tmp_path):
    sv, sre, repo = make_services()
    sv.cache = None
    for i in range(2):
        await go(sv, i)
    sre.chaos.configure(cosmos_429_rate=1.0)
    for i in range(3):
        await go(sv, i)
    await go(sv, 3)                                                  # circuit open: degraded by design
    assert sre.circuit_state == "open"
    sre.drain()
    rca = rca_for(sv, tmp_path)
    out = await rca.run(trigger())

    hyps = out["analysis"]["hypotheses"]
    assert hyps[0]["id"] == "H-COSMOS" and hyps[0]["rank"] == 1 and hyps[0]["score"] > 0.5
    assert set(hyps[0]["trace_ids"]) <= trace_ids(repo)              # evidence = real trace ids from the store
    assert out["analysis"]["classification"]["breaker"] == 3         # open-circuit refusals are consequences, not causes
    md = out["report"]
    assert md.startswith("# RCA: Cosmos DB throttling") and all(sec(md, s) for s in SECTIONS)
    assert hyps[0]["trace_ids"][0] in md and "Fault injection was used" in md and "set: cosmos_429_rate=1.0" in md   # honest about the drill
    assert "circuit OPEN" in md and out["writer"].startswith("template")
    # files: timestamped report + mirror
    rep, latest = Path(out["paths"]["report"]), Path(out["paths"]["latest"])
    assert rep.parent == tmp_path / "rca" and rep.name.startswith("RCA-") and rep.name.endswith(".md")
    assert latest == tmp_path / "RCA_report.md" and latest.read_text() == rep.read_text() == md


async def test_report_discloses_fault_injection_even_after_it_was_cleared(make_services, tmp_path):
    sv, sre, repo = make_services()
    sv.cache = None
    sre.chaos.configure(llm_429_rate=1.0)
    for i in range(3):
        await go(sv, i)
    sre.chaos.clear()
    out = await rca_for(sv, tmp_path).run(trigger())
    assert "Fault injection was used" in out["report"] and "set: llm_429_rate=1.0" in out["report"] and "cleared" in out["report"]
    clean = make_services()[0]
    assert clean.sre.chaos.injected_since(0) is None


async def test_latency_and_mcp_timeouts_are_correlated_with_query_plans(make_services, tmp_path):
    sv, sre, repo = make_services(sre_p95_open_ms=100000.0)
    sv.cache = None
    for i in range(3):
        await go(sv, i)
    sre.chaos.configure(latency_ms=400, mcp_timeout_rate=1.0)
    for i in range(4):
        await go(sv, i)
    out = await rca_for(sv, tmp_path).run(trigger())
    by_id = {h["id"]: h for h in out["analysis"]["hypotheses"]}
    assert {"H-LATENCY", "H-MCP"} <= set(by_id)
    lat = by_id["H-LATENCY"]
    assert lat["category"] == "infra_latency"                        # plan says traversal compute is tiny -> the delay is outside it
    assert any("query plans: in-process traversal took" in f for f in lat["facts"])
    assert "mcp_error" not in json.dumps(by_id["H-MCP"]) and "timeout" in by_id["H-MCP"]["facts"][0]
    assert out["analysis"]["stage_means_ms"]["spike"]["graph_traversal_ms"] > 300
    assert "first MCP fallback" in out["report"]


async def test_llm_429_storm_is_diagnosed(make_services, tmp_path):
    sv, sre, repo = make_services()
    sv.cache = None
    sre.chaos.configure(llm_429_rate=1.0)
    for i in range(3):
        await go(sv, i)
    out = await rca_for(sv, tmp_path).run(trigger())
    h = out["analysis"]["hypotheses"][0]
    assert h["id"] == "H-LLM429" and h["affected_requests"] == 3 and "saved by the fallback" in h["facts"][0]


async def test_healthy_traffic_yields_a_no_anomaly_report(make_services, tmp_path):
    sv, sre, repo = make_services()
    sv.cache = None
    for i in range(3):
        await go(sv, i)
    out = await rca_for(sv, tmp_path).run(trigger())
    assert out["analysis"]["hypotheses"] == [] and out["report"].startswith("# RCA: No anomaly found")


def test_hop_cap_low_faithfulness_hypothesis():
    from src.config import Settings
    s = Settings(_env_file=None)
    tr = [{"trace_id": f"{i:032x}", "ts": f"2026-01-01T00:00:0{i}Z", "latency_ms": 50, "status": "partial", "faithfulness": 0.6, "hops": 1,
           "hops_requested": 3, "stage_ms": {}} for i in range(3)] + [{"trace_id": "f" * 32, "ts": "2026-01-01T00:00:09Z", "latency_ms": 40,
                                                                          "status": "verified", "faithfulness": 1.0, "hops": 3, "hops_requested": 3}]
    h = hypothesize(tr, classify(tr, s), [])
    assert h[0]["id"] == "H-HOPCAP" and h[0]["affected_requests"] == 3 and h[0]["trace_ids"][0] == f"{0:032x}"


# ------------------------------------------------------------------ the writer: LLM at temperature 0, validated
class FakeRouter:
    def __init__(self, fn):
        self.fn, self.calls = fn, []

    async def ainvoke(self, messages, prefer_fallback=False, fault=None):
        self.calls.append(messages)
        return LLMResponse(self.fn(messages), "fake-gpt", False)


async def storm(make_services):
    sv, sre, repo = make_services()
    sv.cache = None
    sre.chaos.configure(cosmos_429_rate=1.0)
    for i in range(3):
        await go(sv, i)
    return sv, repo


def good_md(messages):
    data = json.loads(messages[-1].content)
    tid = data["hypotheses"][0]["trace_ids"][0]
    return ("# RCA: Cosmos throttling\n\n## Summary\nx\n## Timeline (UTC)\n| t | e |\n## Impact\nx\n## Root cause\nCosmos 429\n"
            f"## Evidence (trace IDs)\n- {tid}\n## Contributing factors\nnone\n## Remediation steps\n1. raise RU/s\n## Prevention actions\n- alerts\n")


async def test_llm_writes_the_report_when_output_is_valid(make_services, tmp_path):
    sv, repo = await storm(make_services)
    router = FakeRouter(good_md)
    out = await rca_for(sv, tmp_path, llm=router).run(trigger())
    assert out["writer"] == "LLM fake-gpt (temperature 0)" and out["report"].startswith("# RCA: Cosmos throttling")
    system, human = router.calls[0]
    assert "ONLY facts" in system.content and json.loads(human.content)["hypotheses"][0]["id"] == "H-COSMOS"
    assert "cosmos_429_rate=1.0" in json.loads(human.content)["drill"]   # the writer is told this is a fault-injection drill


async def test_invalid_llm_output_falls_back_to_the_template(make_services, tmp_path):
    sv, repo = await storm(make_services)
    invented = lambda m: good_md(m) + "\nAlso see " + "ab" * 16 + "\n"                     # trace id that is not in the evidence
    out = await rca_for(sv, tmp_path, llm=FakeRouter(invented)).run(trigger())
    assert out["writer"].startswith("template (LLM output rejected: cites unknown trace id") and all(sec(out["report"], s) for s in SECTIONS)
    out = await rca_for(sv, tmp_path, llm=FakeRouter(lambda m: "# just prose")).run(trigger())
    assert "missing section" in out["writer"]

    class Down:
        async def ainvoke(self, *a, **k):
            raise RuntimeError("provider down")
    out = await rca_for(sv, tmp_path, llm=Down()).run(trigger())
    assert out["writer"] == "template (LLM unavailable: RuntimeError)" and out["report"].startswith("# RCA:")


async def test_live_mode_builds_a_temperature_zero_router(make_services, tmp_path, monkeypatch):
    sv, repo = await storm(make_services)
    sv.settings.llm_mode, sv.settings.synthesis_temperature = "live", 0.7
    seen = []
    import src.graph.llm as llm
    monkeypatch.setattr(llm, "get_llm", lambda s: (seen.append(s.synthesis_temperature), FakeRouter(good_md))[1])
    out = await rca_for(sv, tmp_path).run(trigger())
    assert seen == [0.0] and out["writer"].startswith("LLM")
    assert sv.settings.synthesis_temperature == 0.7                  # the shared settings were not mutated


def test_validate_report_rules():
    ids = {"a" * 32}
    ok = "## Timeline\n## Impact\n## Root cause\n## Evidence " + "a" * 32 + "\n## Contributing factors\n## Remediation\n## Prevention\n"
    assert validate_report(ok, ids) is None
    assert "missing section: Prevention" == validate_report(ok.replace("## Prevention", ""), ids)
    assert "cites no trace ids" == validate_report(ok.replace("a" * 32, ""), ids)


async def test_report_is_scrubbed_of_phi(make_services, tmp_path):
    sv, repo = await storm(make_services)

    class Leaky:
        source = "fake"
        async def traces(self, t, n):
            rows = repo.recent_traces(t, n)["traces"]
            rows[0]["error"] = "failed for John Smith SSN 123-45-6789"
            return rows
        async def latency_stats(self, t, w): return None
        async def incidents(self, t, s, n): return []
    out = await rca_for(sv, tmp_path, reader=Leaky()).run(trigger())
    assert "123-45-6789" not in out["report"] and "John Smith" not in out["report"]
    assert "123-45-6789" not in Path(out["paths"]["report"]).read_text()


async def test_reader_failure_still_produces_a_report(make_services, tmp_path):
    sv, _, _ = make_services()

    class Broken:
        source = "broken"
        async def traces(self, *a): raise ConnectionError("mcp down")
        async def latency_stats(self, *a): return None
        async def incidents(self, *a): return []
    out = await rca_for(sv, tmp_path, reader=Broken()).run(trigger())
    assert "read errors" in out["report"] and "mcp down" in out["report"]


# ------------------------------------------------------------------ event-driven trigger from SRE alerts
async def test_sre_alerts_trigger_rca_on_open_and_recovery_with_debounce(make_services, tmp_path, clock):
    sv, sre, repo = make_services()
    sv.cache = None
    rca = rca_for(sv, tmp_path)
    rca.attach(sre)
    sre.chaos.configure(cosmos_429_rate=1.0)
    for i in range(3):
        await go(sv, i)                                              # circuit opens -> critical alert -> RCA (async)
    assert sre.circuit_state == "open"
    sre.drain()
    rca.wait_idle()
    assert len(rca.reports) == 1 and "circuit OPEN" in Path(rca.reports[0]["paths"]["report"]).read_text()
    assert "Cosmos DB throttling" in (tmp_path / "RCA_report.md").read_text()
    # a second OPEN inside the cooldown does not produce another report
    rca.on_alert({"kind": "transition", "state": "open", "seq": 99}, [T])
    rca.wait_idle()
    assert len(rca.reports) == 1
    # recovery -> one final report
    clock.advance(31)
    sre.chaos.clear()
    for i in range(sv.settings.sre_half_open_probes):
        await go(sv, i)
    assert sre.circuit_state == "closed"
    sre.drain()
    rca.wait_idle()
    assert len(rca.reports) == 2 and "circuit CLOSED" in (tmp_path / "RCA_report.md").read_text()
    # non-transition / throttle alerts never trigger
    rca.on_alert({"kind": "throttle", "state": None, "seq": 100}, [T])
    rca.wait_idle()
    assert len(rca.reports) == 2


async def test_default_services_wire_the_rca_agent_when_enabled(make_services):
    sv, sre, repo = make_services(rca_auto=True)
    from src.graph.services import Services
    sv2 = Services.build(sv.retriever, sv.settings)
    assert isinstance(sv2.rca, RCAAgent) and sv2.sre._listeners
    assert make_services()[0].rca is None                           # tests run with RCA_AUTO=false


# ------------------------------------------------------------------ reading through the real mcp-telemetry-store
async def test_mcp_reader_reads_traces_incidents_and_latency_over_stdio(server_env):  # noqa: F811
    box = MCPToolbox(default_connections(transport="stdio", env=server_env), timeout_s=30, retries=1)
    r = MCPTelemetryReader(box)
    traces = await r.traces("HOSP_A", 10)
    assert {t["trace_id"] for t in traces} == {"trace0", "trace1", "trace2"}
    stats = await r.latency_stats("HOSP_A", "900s")
    assert stats["max"] == 1000.0
    inc = await r.incidents("HOSP_A", "900s", 10)
    assert inc == [] or all("title" in i for i in inc)
    assert "Cosmos 429 throttling" in [i["title"] for i in await r.incidents("HOSP_A", "7d", 10)]


def test_latest_mirror_is_the_file_served_by_the_api():
    from src.api import main
    from src.agents.rca_agent import _resolve
    assert _resolve(make_settings().rca_latest_path) == main.RCA_PATH
