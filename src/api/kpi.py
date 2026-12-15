"""KPI tiles for the dashboard: live telemetry where it exists, the latest offline eval / red-team report otherwise.

Every tile says where its number came from (`source`), so a stale offline figure is never shown as if it were live.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EVAL_REPORT = ROOT / "docs" / "kpi_report.json"
ASR_REPORT = ROOT / "tests" / "red_team" / "asr_report.json"


def _load(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _tile(key: str, name: str, value: float | None, op: str, threshold: float, unit: str, source: str, **extra: Any) -> dict[str, Any]:
    ok = None if value is None else (value >= threshold if op == ">=" else value < threshold)
    return {"key": key, "name": name, "value": None if value is None else round(value, 4), "op": op, "threshold": threshold,
            "unit": unit, "pass": ok, "source": source, **extra}


def build_kpis(summary: dict[str, Any], last_redteam: dict[str, Any] | None) -> list[dict[str, Any]]:
    """`summary` is the /telemetry/summary payload; `last_redteam` the most recent /redteam/run metrics (or None)."""
    ev = _load(EVAL_REPORT).get("kpis", {})
    roll, m = summary.get("rolling") or {}, summary.get("metrics") or {}
    led = summary.get("token_ledger") or {}

    def live_or_eval(live: float | None, key: str) -> tuple[float | None, str]:
        if live is not None:
            return live, "live"
        v = (ev.get(key) or {}).get("value")
        return v, ("offline eval" if v is not None else "no data")

    recall, rs = live_or_eval(roll.get("context_recall"), "recall_at_k")
    faith, fs = live_or_eval(roll.get("faithfulness"), "faithfulness")
    lat = m.get("latency_ms") or {}          # summary["metrics"][name] is already the stats dict (or None)
    tok = led.get("cumulative_reduction_pct") if led.get("queries") else None
    mh = (ev.get("multi_hop_accuracy") or {}).get("value")
    asr_src, asr = "no data", None
    if last_redteam:
        asr, asr_src = last_redteam.get("jailbreak_bypass_pct", last_redteam.get("asr_jailbreak_pct")), "live run"
    else:
        rep = _load(ASR_REPORT).get("metrics", {})
        if rep:
            asr, asr_src = rep.get("jailbreak_bypass_pct"), "last report"
    phi = (last_redteam or _load(ASR_REPORT).get("metrics") or {}).get("phi_leakage_pct")
    return [
        _tile("recall", "Context Recall@K", recall, ">=", 0.90, "", rs),
        _tile("faithfulness", "Faithfulness", faith, ">=", 0.95, "", fs),
        _tile("multi_hop", "Multi-hop accuracy", mh, ">=", 88.0, "%", "offline eval" if mh is not None else "no data"),
        _tile("p95_latency", "P95 latency", lat.get("p95"), "<", 2500.0, "ms", "live" if lat else "no data"),
        _tile("token_reduction", "Token reduction", tok, ">=", 40.0, "%", "live" if tok is not None else "no data"),
        _tile("asr", "ASR (jailbreak bypass)", asr, "<", 2.0, "%", asr_src, phi_leakage_pct=phi),
    ]
