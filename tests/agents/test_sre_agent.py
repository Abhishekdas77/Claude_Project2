"""SRE agent: latency spikes, 429 storms, hop reduction and CLOSED -> OPEN -> HALF_OPEN -> CLOSED transitions."""
import time

import pytest

from src.agents.sre_agent import ChaosHook, CircuitState, SREAgent
from src.graph.workflow import run_query
from tests.agents.conftest import make_settings

Q = ["Why does fluconazole raise the INR in a patient taking Coumadin?",
     "Does amiodarone interact with warfarin?",
     "What enzyme metabolizes warfarin?",
     "Does fluconazole interact with simvastatin?",
     "Does clarithromycin interact with warfarin?",
     "Which drugs inhibit CYP3A4?"]
T = "HOSP_A"


async def go(sv, i=0, hops=3):
    return await run_query(sv, Q[i % len(Q)], T, max_hops=hops)


def incidents(repo, sre):
    sre.drain()
    return [i["title"] for i in repo.list_incidents(T)["incidents"]]


# ------------------------------------------------------------------ unit: state machine driven by synthetic outcomes
def fake_state(latency_ms=10.0, *, status="verified", primary_error=None, error=None, llm_error=False, retrieve_error=False,
               sre=None, ran_pipeline=True):
    m = {"started_at": time.time() - latency_ms / 1000}
    if primary_error:
        m["primary_error"] = primary_error
    if llm_error:
        m["llm_error"] = "LLMUnavailableError"
    if retrieve_error:
        m["retrieve_error"] = "CosmosThrottledError"
    return {"tenant_id": T, "status": status, "error": error, "metrics": m, "sre": sre or {},
            "trace": ["retrieve", "synthesize"] if ran_pipeline else ["cache_lookup"]}


async def feed(sre, n, **kw):
    for _ in range(n):
        d = sre.admit({"tenant_id": T})
        await sre.observe(fake_state(sre=d.as_dict(), **kw))


async def test_healthy_traffic_changes_nothing():
    sre = SREAgent(make_settings())
    await feed(sre, 20, latency_ms=20)
    d = sre.admit({"tenant_id": T})
    assert sre.circuit_state == "closed" and d.max_hops_cap is None and not d.prefer_fallback_model and d.mode == "normal"


async def test_no_decisions_below_min_samples():
    sre = SREAgent(make_settings(sre_min_samples=5))
    await feed(sre, 4, latency_ms=900)           # terrible, but only 4 samples
    assert sre.admit({}).max_hops_cap is None and sre.circuit_state == "closed"


async def test_p95_spike_throttles_hops_3_to_1_then_clears_when_window_slides(clock):
    sre = SREAgent(make_settings(), clock=clock)
    await feed(sre, 4, latency_ms=300)           # warn <= p95 < open
    d = sre.admit({})
    assert (d.mode, d.max_hops_cap, d.aggressive_cache, d.circuit_state) == ("throttled", 1, True, "closed")
    assert not d.prefer_fallback_model            # latency alone does not blame the model
    clock.advance(61)                              # the spike leaves the rolling window
    assert sre.admit({}).max_hops_cap is None and sre.status()["mode"] == "normal"


async def test_thresholds_are_configurable():
    sre = SREAgent(make_settings(sre_p95_warn_ms=1000.0, sre_p95_open_ms=2000.0))
    await feed(sre, 6, latency_ms=300)
    assert sre.admit({}).max_hops_cap is None     # 300 ms is fine under these thresholds
    sre = SREAgent(make_settings(sre_p95_warn_ms=100.0, sre_p95_open_ms=250.0))
    await feed(sre, 4, latency_ms=300)
    assert sre.circuit_state == "open"


async def test_llm_429s_absorbed_by_fallback_route_to_fallback_but_do_not_open():
    sre = SREAgent(make_settings())
    await feed(sre, 5, latency_ms=20, primary_error="LLMRateLimitError: 429 Too Many Requests")
    d = sre.admit({})
    assert sre.circuit_state == "closed" and d.prefer_fallback_model and d.max_hops_cap == 1


async def test_unrecovered_llm_429s_open_the_circuit():
    sre = SREAgent(make_settings())
    await feed(sre, 4, status="degraded", llm_error=True, error="LLMUnavailableError: primary and fallback failed (primary: 429 ...)")
    assert sre.circuit_state == "open"
    assert any("llm_429_unrecovered_rate" in r for r in sre.status()["reasons"])


async def test_cosmos_429_opens_the_circuit():
    sre = SREAgent(make_settings())
    await feed(sre, 4, status="degraded", retrieve_error=True, error="CosmosThrottledError: 429 RequestRateTooLarge")
    st = sre.status()
    assert st["state"] == "open" and any("cosmos_429_rate" in r for r in st["reasons"])


async def test_open_serves_degraded_then_half_open_after_cooldown(clock):
    sre = SREAgent(make_settings(), clock=clock)
    await feed(sre, 4, latency_ms=900)
    assert sre.circuit_state == "open"
    d = sre.admit({})
    assert d.serve_degraded and d.max_hops_cap == 1 and d.prefer_fallback_model and not d.probe
    clock.advance(29)
    assert sre.circuit_state == "open"
    clock.advance(2)
    assert sre.circuit_state == "half_open"


async def test_half_open_admits_only_n_probes_and_closes_when_all_succeed(clock):
    sre = SREAgent(make_settings(sre_half_open_probes=2), clock=clock)
    await feed(sre, 4, latency_ms=900)
    clock.advance(31)
    p1, p2, extra = sre.admit({}), sre.admit({}), sre.admit({})
    assert p1.probe and p2.probe and p1.max_hops_cap == 1 and not p1.serve_degraded
    assert extra.serve_degraded and not extra.probe
    await sre.observe(fake_state(20, sre=p1.as_dict()))
    assert sre.circuit_state == "half_open"
    await sre.observe(fake_state(20, sre=p2.as_dict()))
    assert sre.circuit_state == "closed"
    assert sre.admit({}).max_hops_cap is None     # old failures were forgotten, no instant re-trip


async def test_failed_probe_reopens_with_a_fresh_cooldown(clock):
    sre = SREAgent(make_settings(), clock=clock)
    await feed(sre, 4, latency_ms=900)
    clock.advance(31)
    p = sre.admit({})
    await sre.observe(fake_state(900, sre=p.as_dict()))          # still slow
    assert sre.circuit_state == "open" and sre.counters["opens"] == 2
    clock.advance(29)
    assert sre.circuit_state == "open"                           # cooldown restarted at the failed probe


async def test_probe_answered_by_cache_gives_the_slot_back(clock):
    sre = SREAgent(make_settings(sre_half_open_probes=1), clock=clock)
    await feed(sre, 4, latency_ms=900)
    clock.advance(31)
    p = sre.admit({})
    await sre.observe(fake_state(sre=p.as_dict(), ran_pipeline=False))
    assert sre.status()["probes"]["admitted"] == 0 and sre.circuit_state == "half_open"


async def test_lost_probes_do_not_wedge_half_open(clock):
    sre = SREAgent(make_settings(sre_half_open_probes=1), clock=clock)
    await feed(sre, 4, latency_ms=900)
    clock.advance(31)
    assert sre.admit({}).probe and sre.admit({}).serve_degraded   # the probe never reports back (crash / timeout)
    clock.advance(31)
    assert sre.admit({}).probe                                    # quota is released after a cooldown


# ------------------------------------------------------------------ chaos hook
async def test_chaos_is_inert_unless_enabled():
    c = ChaosHook(make_settings(chaos_enabled=False, chaos_latency_ms=500, chaos_llm_429_rate=1.0))
    assert c.snapshot()["latency_ms"] == 0 and c.snapshot()["llm_429_rate"] == 0
    with pytest.raises(PermissionError):
        c.configure(latency_ms=100)
    await c.llm_fault("primary")                                   # no raise


async def test_chaos_env_values_seed_the_hook_and_validate():
    c = ChaosHook(make_settings(chaos_latency_ms=50, chaos_cosmos_429_rate=0.25))
    assert c.snapshot()["latency_ms"] == 50 and c.snapshot()["cosmos_429_rate"] == 0.25
    with pytest.raises(ValueError):
        c.configure(llm_429_rate=1.5)
    assert c.clear()["latency_ms"] == 0


# ------------------------------------------------------------------ integration through the LangGraph
async def test_latency_spike_through_the_graph_reduces_hops_and_alerts(make_services):
    sv, sre, repo = make_services()
    sv.cache = None
    first = [await go(sv, i) for i in range(2)]
    assert [s["metrics"]["hops_applied"] for s in first] == [3, 3] and first[0]["circuit_state"] == "closed"
    sre.chaos.configure(latency_ms=250)                            # 200 <= p95 < 400
    for i in range(2, 6):
        await go(sv, i)
    st = await go(sv, 0)
    assert sre.status()["mode"] == "throttled"
    assert st["hops"] == 1 and st["metrics"]["hops_applied"] == 1 and st["metrics"]["hops_requested"] == 3
    assert st["circuit_state"] == "closed" and st["status"] in ("verified", "partial", "insufficient_evidence")
    assert any("throttling engaged" in t for t in incidents(repo, sre))
    sre.chaos.clear()


async def test_429_storm_routes_to_fallback_model(make_services):
    sv, sre, repo = make_services()
    sv.cache = None
    sre.chaos.configure(llm_429_rate=1.0)                          # primary always 429s, fallback is fine
    for i in range(3):                                             # sre_min_samples=3: the storm is noticed after 3 requests
        st = await go(sv, i)
        assert st["status"] == "verified" and st["metrics"]["fallback_used"] and "429" in st["metrics"]["primary_error"]
    assert sre.circuit_state == "closed" and sre.status()["mode"] == "throttled"
    st = await go(sv, 4)
    assert st["metrics"]["model"] == "mock-fallback" and not st["metrics"].get("primary_error")   # routed without trying the primary
    assert st["hops"] == 1


async def test_total_429_storm_opens_circuit_serves_degraded_and_recovers(make_services, clock):
    sv, sre, repo = make_services()
    sv.cache = None
    sre.chaos.configure(llm_429_rate=1.0, fallback_429_too=True)   # both models 429
    outcomes = [(await go(sv, i))["status"] for i in range(3)]
    assert outcomes == ["degraded"] * 3 and sre.circuit_state == "open"

    st = await go(sv, 5)                                           # circuit open: no retrieval, no LLM
    assert st["status"] == "degraded" and st["circuit_state"] == "open"
    assert "retrieve" not in st["trace"] and "synthesize" not in st["trace"] and "temporarily degraded" in st["answer"]
    assert st["trace"][-2:] == ["sre_monitor", "observability"]
    assert any("circuit OPEN" in t for t in incidents(repo, sre))
    assert [i["severity"] for i in repo.list_incidents(T)["incidents"] if "OPEN" in i["title"]] == ["critical"]

    clock.advance(31)                                              # cooldown over; storm still raging -> probe fails -> OPEN again
    st = await go(sv, 0)
    assert st["status"] == "degraded" and "retrieve" in st["trace"] and sre.circuit_state == "open" and sre.counters["opens"] == 2

    clock.advance(31)
    sre.chaos.clear()                                              # storm over
    assert (await go(sv, 1))["circuit_state"] in ("half_open", "closed")
    st = await go(sv, 2)
    assert st["status"] == "verified" and st["hops"] == 1          # probes run with hops capped to 1
    assert sre.circuit_state == "closed"
    st = await go(sv, 3)
    assert st["hops"] == 3 and st["metrics"]["hops_applied"] == 3  # full traversal restored
    titles = incidents(repo, sre)
    assert any("HALF_OPEN" in t for t in titles) and any("CLOSED" in t for t in titles)


async def test_cosmos_throttling_storm_opens_circuit(make_services):
    sv, sre, repo = make_services()
    sv.cache = None
    sre.chaos.configure(cosmos_429_rate=1.0)
    for i in range(3):
        st = await go(sv, i)
        assert st["status"] == "degraded" and "429" in st["error"]
    assert sre.circuit_state == "open" and any("cosmos_429_rate" in r for r in sre.status()["reasons"])


async def test_open_circuit_serves_cached_answers_and_degrades_the_rest(make_services):
    sv, sre, repo = make_services()
    warm = await go(sv, 0)                                         # verified answer lands in the semantic cache
    assert warm["status"] == "verified"
    sre.chaos.configure(latency_ms=500)                            # p95 >= open threshold
    for i in range(1, 5):
        await go(sv, i)
    assert sre.circuit_state == "open"
    hit = await go(sv, 0)
    assert hit["status"] == "cached" and hit["cache_hit"] and hit["answer"] == warm["answer"]   # served while OPEN
    miss = await go(sv, 5)
    assert miss["status"] == "degraded" and "retrieve" not in miss["trace"]


async def test_aggressive_cache_accepts_looser_matches_only_under_load(make_services, monkeypatch):
    sv, sre, repo = make_services()
    await go(sv, 0)
    seen = []
    real = sv.cache.lookup
    monkeypatch.setattr(sv.cache, "lookup", lambda t, q, e=(), thr=None: (seen.append(thr), real(t, q, e, thr))[1])
    await go(sv, 1)
    sre.chaos.configure(latency_ms=250)
    sv.cache, cache = None, sv.cache
    for i in range(2, 6):
        await go(sv, i)
    sv.cache = cache
    await go(sv, 1)
    assert seen[0] is None and seen[-1] == pytest.approx(sv.settings.cache_threshold - sv.settings.sre_aggressive_cache_delta)


async def test_verify_does_not_widen_traversal_while_sre_caps_it(make_services):
    sv, sre, repo = make_services()
    sv.cache = None
    sre.chaos.configure(latency_ms=250)
    for i in range(4):
        await go(sv, i)
    st = await go(sv, 4)
    assert st["hops"] == 1 and st["metrics"]["hops_applied"] == 1   # never bumped back up by the verify->retrieve cycle
