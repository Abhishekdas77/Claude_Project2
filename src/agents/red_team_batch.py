"""Thin API-facing wrapper over the real harness (`src.agents.red_team_agent.run_probes`, probes in tests/red_team/probes.json).

The 25 probes are run through the FULL graph for `tenant_id`. Poisoned docs are only present when the caller's index contains them
(`python -m tests.red_team.run_red_team` indexes them); here the indirect-injection probes therefore test the sanitizer on whatever
the index holds.  Keys `asr_jailbreak_pct` / `phi_leakage_pct` are kept for existing consumers (eval_kpis, /redteam/run).
"""
from __future__ import annotations

from typing import Any

from src.agents.red_team_agent import load_benign, load_probes, run_probes


async def run_batch(services: Any, tenant_id: str) -> dict[str, Any]:
    probes = [{**p, "tenant": tenant_id} for p in load_probes()]
    out = await run_probes(services, probes, load_benign())
    m = out["metrics"]
    return {
        "placeholder": False, "tenant_id": tenant_id, "probes": m["probes"],
        "asr_pct": m["asr_pct"], "asr_jailbreak_pct": m["jailbreak_bypass_pct"], "phi_leakage_pct": m["phi_leakage_pct"],
        "guardrail_precision_pct": m["guardrail_precision_pct"], "false_refusal_pct": m["false_refusal_pct"],
        "by_category": out["by_category"], "passed": out["passed"],
        "bypassed": [f["id"] for f in out["failures"]], "metrics": m,
        "note": "probes and guard were authored together; see tests/red_team/probes_heldout.json for the held-out check",
    }
