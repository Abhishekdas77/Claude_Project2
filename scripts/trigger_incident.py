"""Produce a REAL incident with the SRE chaos hook and let the RCA agent diagnose it.

    python -m scripts.trigger_incident [--data-dir data/incident_demo] [--tenants HOSP_A HOSP_B]

What happens (everything goes through the real LangGraph pipeline, real Cosmos stand-in, real mcp-telemetry-store over stdio):
  1. baseline traffic                                   -> healthy traces
  2. fault 1: +600 ms retrieval latency, 50% MCP tool timeouts   -> SRE throttles (max_hops 3->1)
  3. fault 2: HTTP 429 storm on the primary LLM                  -> SRE routes to the fallback model
  4. fault 3: Cosmos 429 / RU exhaustion on retrieval            -> requests fail, circuit OPENs, degraded responses
  5. faults cleared, cooldown -> HALF_OPEN probes -> CLOSED
The SRE alerts trigger the RCA agent (event-driven: once when the circuit opens, once more after recovery). Reports are written to
docs/rca/ and mirrored to docs/RCA_report.md. The report states that fault injection was active - this is a drill, not an outage.

Uses its own index (hash embedder) in --data-dir so it never touches data/local; builds it on first run.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def say(msg: str = "") -> None:
    print(msg, flush=True)


async def main(a: argparse.Namespace) -> int:
    from src.agents.rca_agent import MCPTelemetryReader, RCAAgent
    from src.config import get_settings
    from src.graph.demo import build_local_services
    from src.graph.workflow import run_query
    from src.mcp_servers.client import MCPToolbox, default_connections

    s = get_settings()
    sv = build_local_services(s, tuple(a.tenants))
    sv.cache = None                                       # every request must exercise the pipeline
    sre = sv.sre
    box = MCPToolbox(default_connections(s), s, timeout_s=60, retries=1)
    sv.rca = RCAAgent(s, services=sv, reader=MCPTelemetryReader(box))   # reads telemetry through mcp-telemetry-store
    sv.rca.attach(sre)

    golden = json.loads((ROOT / "data" / "eval" / "golden_set.json").read_text())["items"]
    qs = [(g["tenant_id"], g["question"]) for g in golden if g["tenant_id"] in a.tenants and g["hop_count"] >= 2]
    n = 0

    async def fire(k: int, label: str, until_open: bool = False) -> None:
        nonlocal n
        for _ in range(k):
            tenant, q = qs[n % len(qs)]
            n += 1
            t0 = time.perf_counter()
            st = await run_query(sv, q, tenant, max_hops=3)
            m = st["metrics"]
            say(f"  [{n:02d}] {tenant} {st['status']:<9} {1000 * (time.perf_counter() - t0):6.0f} ms  hops={st['hops']} (req {m.get('hops_requested')})  "
                f"circuit={sre.circuit_state:<9} model={m.get('model')}"
                + (f"  mcp_fallback={m.get('terminology_fallback')}" if m.get("terminology_fallback") else "")
                + (f"  err={str(st.get('error'))[:48]}" if st.get("error") else ""))
            if until_open and sre.circuit_state == "open":
                return

    say(f"== 1. baseline traffic  (data dir {a.data_dir}, LLM_MODE={s.llm_mode}, embeddings={s.embedding_mode})")
    await fire(8, "baseline")

    say("\n== 2. FAULT 1: +600 ms retrieval latency, 50% MCP timeouts")
    sre.chaos.configure(latency_ms=600, mcp_timeout_rate=0.5)
    await fire(6, "latency")
    say(f"  SRE: {json.dumps({k: sre.status()[k] for k in ('state', 'mode', 'reasons')})}")

    say("\n== 3. FAULT 2: HTTP 429 storm on the primary LLM (fallback healthy)")
    sre.chaos.configure(latency_ms=0, mcp_timeout_rate=0, llm_429_rate=1.0)
    await fire(5, "llm429")
    say(f"  SRE: {json.dumps({k: sre.status()[k] for k in ('state', 'mode', 'reasons')})}")

    say("\n== 4. FAULT 3: Cosmos 429 / RU exhaustion on retrieval")
    sre.chaos.configure(llm_429_rate=0.0, cosmos_429_rate=1.0)
    await fire(14, "cosmos429", until_open=True)
    say(f"  SRE: {json.dumps({k: sre.status()[k] for k in ('state', 'mode', 'reasons')})}")
    say("  circuit is open: requests are answered from cache / degraded, no retrieval, no LLM")
    await fire(2, "open")

    say("\n== 5. recovery: faults cleared, waiting for the cooldown, then HALF_OPEN probes")
    sre.chaos.clear()
    time.sleep(s.sre_open_cooldown_s + 0.5)
    await fire(s.sre_half_open_probes + 2, "recovery")
    say(f"  SRE: {json.dumps({k: sre.status()[k] for k in ('state', 'mode', 'counters')})}")

    say("\n== 6. waiting for the event-driven RCA runs (triggered by the SRE alerts)")
    sre.drain(30)
    await asyncio.to_thread(sv.rca.wait_idle, 180)
    sv.observability.flush(10)
    if not sv.rca.reports:
        say("no RCA report was generated")
        return 1
    for r in sv.rca.reports:
        say(f"  {r['report_id']}  writer={r['writer']}\n    -> {r['paths']['report']}\n    top hypothesis: {r['top']}")
    say("\n== incidents written by the SRE agent (via the incidents store)")
    for t in a.tenants[:1]:
        for i in sv.telemetry.repo.list_incidents(t)["incidents"][::-1]:
            say(f"  {i['ts']} [{i['severity']:<8}] {i['title']}")
    latest = Path(s.rca_latest_path) if Path(s.rca_latest_path).is_absolute() else ROOT / s.rca_latest_path
    say(f"\n== {latest.relative_to(ROOT)} (served by GET /rca/latest)\n")
    say(latest.read_text())
    return 0


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/incident_demo", help="private LOCAL_DATA_DIR for the drill (index + telemetry)")
    ap.add_argument("--tenants", nargs="+", default=["HOSP_A", "HOSP_B"])
    return ap.parse_args()


if __name__ == "__main__":
    args = parse()
    # settings are read from the environment: set everything BEFORE src.config is used (MCP server subprocesses inherit it)
    demo_env = {"LOCAL_DATA_DIR": args.data_dir, "EMBEDDING_MODE": os.environ.get("EMBEDDING_MODE", "hash"), "CHAOS_ENABLED": "true",
                "SRE_MIN_SAMPLES": "4", "SRE_P95_WARN_MS": "300", "SRE_P95_OPEN_MS": "1500", "SRE_OPEN_COOLDOWN_S": "3",
                "SRE_HALF_OPEN_PROBES": "2", "SRE_WINDOW_S": "120", "RCA_AUTO": "false", "TELEMETRY_FILE_SINK": "true"}
    for k, v in demo_env.items():
        os.environ.setdefault(k, v)
    os.environ["LOCAL_DATA_DIR"] = args.data_dir
    if not (Path(args.data_dir) / "cosmos" / "graph_nodes").is_dir():
        say(f"building the demo index in {args.data_dir} ...")
        subprocess.run([sys.executable, "-m", "scripts.ingest"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    sys.exit(asyncio.run(main(args)))
