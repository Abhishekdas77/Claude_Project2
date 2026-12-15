"""Sample the system under load: /telemetry/summary + /sre/status every N seconds, Container Apps replica count, and (at the end) Cosmos RU metrics.

    python scripts/load_infra_probe.py --url https://<fqdn> --key <admin key> --out tests/load/results/infra_during_load.json
Runs until SIGTERM/SIGINT (or --max-seconds), then writes the JSON. `az` parts are optional: they need the CLI, a login, and
AZ_RESOURCE_GROUP + AZ_APP_NAME (replicas) / COSMOS_ACCOUNT + COSMOS_RG (RU metrics); anything unavailable is recorded under `notes`, never fatal.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

STOP = False


def _stop(*_: object) -> None:
    global STOP
    STOP = True


def get(url: str, key: str, timeout: float = 10.0) -> tuple[int, object]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"X-API-Key": key}), timeout=timeout) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")[:200]}
    except Exception as e:   # noqa: BLE001 - a flaky probe must never stop the load test
        return 0, {"error": f"{type(e).__name__}: {e}"[:200]}


def az(args: list[str], timeout: float = 60.0) -> tuple[bool, object]:
    try:
        p = subprocess.run(["az", *args, "-o", "json"], capture_output=True, text=True, timeout=timeout)
    except Exception as e:   # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"
    if p.returncode != 0:
        return False, p.stderr.strip()[:300]
    try:
        return True, json.loads(p.stdout or "null")
    except ValueError:
        return False, p.stdout[:200]


def summarize_telemetry(tenant: str, body: dict) -> dict:
    m = body.get("metrics", {})
    lat = m.get("latency_ms") or {}
    return {"tenant": tenant, "latency_ms": {k: lat.get(k) for k in ("count", "mean", "p50", "p95", "p99", "max")},
            "faithfulness_mean": (m.get("faithfulness") or {}).get("mean"), "token_reduction_mean": (m.get("token_reduction_pct") or {}).get("mean"),
            "cache": body.get("cache"), "rolling": body.get("rolling"), "observability": body.get("observability")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=15.0)
    ap.add_argument("--max-seconds", type=float, default=6 * 3600)
    ap.add_argument("--tenants", default="HOSP_A,HOSP_B,HOSP_C")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    base, notes, samples = a.url.rstrip("/"), [], []
    rg, app = os.environ.get("AZ_RESOURCE_GROUP"), os.environ.get("AZ_APP_NAME")
    have_az = shutil.which("az") is not None
    if not have_az:
        notes.append("az CLI not found: no replica counts / Cosmos RU metrics")
    elif not (rg and app):
        notes.append("AZ_RESOURCE_GROUP / AZ_APP_NAME not set: no replica counts")
    started = dt.datetime.now(dt.timezone.utc)
    t0 = time.time()
    while not STOP and time.time() - t0 < a.max_seconds:
        s: dict = {"t": round(time.time() - t0, 1), "ts": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        s["telemetry"] = []
        for t in a.tenants.split(","):
            code, body = get(f"{base}/telemetry/summary?tenant_id={t}&window=5m", a.key)
            s["telemetry"].append(summarize_telemetry(t, body) if code == 200 and isinstance(body, dict) else {"tenant": t, "error": f"{code} {body}"})
        code, body = get(f"{base}/sre/status", a.key)
        if code == 200 and isinstance(body, dict):
            s["sre"] = {"state": body.get("state"), "mode": body.get("mode"), "reasons": body.get("reasons"), "actions": body.get("actions"),
                        "window": body.get("window"), "counters": body.get("counters")}
        else:
            s["sre"] = {"error": f"{code} {body}"}
        if have_az and rg and app:
            ok, out = az(["containerapp", "replica", "list", "-n", app, "-g", rg, "--query", "[].name"])
            s["replicas"] = len(out) if ok and isinstance(out, list) else None
            if not ok:
                s["replicas_error"] = out
        samples.append(s)
        end = time.time() + a.interval
        while not STOP and time.time() < end:
            time.sleep(0.5)
    ended = dt.datetime.now(dt.timezone.utc)
    cosmos: dict = {}
    acct, crg = os.environ.get("COSMOS_ACCOUNT"), os.environ.get("COSMOS_RG")
    if have_az and acct and crg:
        ok, rid = az(["cosmosdb", "show", "-n", acct, "-g", crg, "--query", "id"])
        if ok:
            span = ["--start-time", (started - dt.timedelta(minutes=1)).strftime("%Y-%m-%dT%H:%M:%SZ"), "--end-time", (ended + dt.timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%SZ"), "--interval", "PT1M"]
            for name, agg, flt in (("NormalizedRUConsumption", "Maximum", None), ("TotalRequestUnits", "Total", None), ("TotalRequests", "Count", "StatusCode eq '429'")):
                cmd = ["monitor", "metrics", "list", "--resource", str(rid), "--metric", name, "--aggregation", agg, *span] + (["--filter", flt] if flt else [])
                ok2, out = az(cmd)
                key = name + ("_429" if flt else "")
                if ok2 and isinstance(out, dict):
                    pts = [{"ts": p.get("timeStamp"), "value": p.get(agg.lower())} for ts in out.get("value", []) for series in ts.get("timeseries", []) for p in series.get("data", [])]
                    vals = [p["value"] for p in pts if p["value"] is not None]
                    cosmos[key] = {"aggregation": agg, "peak": max(vals) if vals else None, "points": pts}
                else:
                    cosmos[key] = {"error": out}
        else:
            notes.append(f"cosmosdb show failed: {rid}")
    elif have_az:
        notes.append("COSMOS_ACCOUNT / COSMOS_RG not set: no Cosmos RU metrics")
    reps = [s["replicas"] for s in samples if s.get("replicas") is not None]
    p95s = [t["latency_ms"]["p95"] for s in samples for t in s["telemetry"] if t.get("latency_ms", {}).get("p95") is not None]
    out = {"base_url": base, "started": started.isoformat(timespec="seconds"), "ended": ended.isoformat(timespec="seconds"), "samples_n": len(samples),
           "summary": {"replicas_max": max(reps) if reps else None, "replicas_min": min(reps) if reps else None, "server_p95_ms_peak": max(p95s) if p95s else None,
                       "circuit_states_seen": sorted({s["sre"].get("state") for s in samples if s["sre"].get("state")}),
                       "cosmos_normalized_ru_peak_pct": (cosmos.get("NormalizedRUConsumption") or {}).get("peak"),
                       "cosmos_429_total": sum(p["value"] or 0 for p in (cosmos.get("TotalRequests_429") or {}).get("points", []))},
           "notes": notes, "cosmos": cosmos, "samples": samples}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"probe: {len(samples)} samples -> {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
