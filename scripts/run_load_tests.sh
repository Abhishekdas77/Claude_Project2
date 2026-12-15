#!/usr/bin/env bash
# Run the k6 stress test and the JMeter plan against BASE_URL while sampling the system.
#
#   BASE_URL=https://<fqdn> API_KEY=<admin key> scripts/run_load_tests.sh            # FULL: k6 ~13 min + JMeter ~35 min
#   PROFILE=smoke BASE_URL=http://127.0.0.1:8000 API_KEY=... scripts/run_load_tests.sh   # ~2 min sanity run
#
# Optional (for the infra capture):  AZ_RESOURCE_GROUP + AZ_APP_NAME (replica counts), COSMOS_ACCOUNT + COSMOS_RG (RU metrics)
# Tuning: PROFILE=full|smoke  ONLY=k6|jmeter  EN_DURATION=<s> (endurance, default 1500)  TP_DURATION=<s> (default 600)  TP_THREADS  EN_THREADS  K6_BIN  JMETER_BIN
# The API rate-limits per key (RATE_LIMIT_PER_MIN, default 120): raise it on the target before a full run, or pass API_KEYS=k1,k2,...
set -Eeuo pipefail
cd "$(dirname "$0")/.."
BASE_URL="${BASE_URL:?set BASE_URL, e.g. https://hcrag-api.<env>.<region>.azurecontainerapps.io}"; BASE_URL="${BASE_URL%/}"
API_KEY="${API_KEY:?set API_KEY (an admin key: /telemetry/summary and /sre/status need it)}"
PROFILE="${PROFILE:-full}"; ONLY="${ONLY:-all}"; R="${RESULTS_DIR:-tests/load/results}"
K6_BIN="${K6_BIN:-k6}"; JMETER_BIN="${JMETER_BIN:-jmeter}"
if [[ "$PROFILE" == smoke ]]; then TP_THREADS="${TP_THREADS:-10}"; TP_RAMP="${TP_RAMP:-5}"; TP_DURATION="${TP_DURATION:-25}"; EN_THREADS="${EN_THREADS:-4}"; EN_RAMP="${EN_RAMP:-3}"; EN_DURATION="${EN_DURATION:-20}"; PROBE_INT=5
else TP_THREADS="${TP_THREADS:-200}"; TP_RAMP="${TP_RAMP:-180}"; TP_DURATION="${TP_DURATION:-600}"; EN_THREADS="${EN_THREADS:-50}"; EN_RAMP="${EN_RAMP:-60}"; EN_DURATION="${EN_DURATION:-1500}"; PROBE_INT=15; fi
EN_DELAY="${EN_DELAY:-$((TP_DURATION + TP_RAMP + 15))}"       # endurance starts after the throughput group has finished
proto="${BASE_URL%%://*}"; hostport="${BASE_URL#*://}"; host="${hostport%%[:/]*}"
port="$(sed -nE 's#^[^:]+://[^:/]+:([0-9]+).*#\1#p' <<<"$BASE_URL")"; port="${port:-$([[ $proto == https ]] && echo 443 || echo 80)}"
mkdir -p "$R"
command -v "$K6_BIN" >/dev/null 2>&1 || [[ "$ONLY" == jmeter ]] || { echo "k6 not found (https://k6.io/docs/get-started/installation/ or set K6_BIN)"; exit 2; }
command -v "$JMETER_BIN" >/dev/null 2>&1 || [[ "$ONLY" == k6 ]] || { echo "jmeter not found (download Apache JMeter 5.6.x or set JMETER_BIN)"; exit 2; }
code="$(curl -s -o /dev/null -w '%{http_code}' -m 20 "$BASE_URL/health" || true)"; [[ "$code" == 200 ]] || { echo "GET $BASE_URL/health -> $code: target not healthy"; exit 3; }
[[ -f tests/load/queries.csv ]] || python scripts/make_load_data.py

echo "==> Target $BASE_URL  profile=$PROFILE  results=$R"
python scripts/load_infra_probe.py --url "$BASE_URL" --key "$API_KEY" --out "$R/infra_during_load.json" --interval "$PROBE_INT" &
PROBE=$!
cleanup() { kill -TERM "$PROBE" 2>/dev/null || true; wait "$PROBE" 2>/dev/null || true; }
trap cleanup EXIT
rc=0

if [[ "$ONLY" == all || "$ONLY" == k6 ]]; then
  echo "==> k6 stress test"
  "$K6_BIN" run -e PROFILE="$PROFILE" -e BASE_URL="$BASE_URL" -e API_KEY="$API_KEY" ${API_KEYS:+-e API_KEYS="$API_KEYS"} -e RESULTS_DIR="$R" tests/load/k6_stress_test.js || rc=$?
  echo "k6 exit code: $rc (99 = a threshold failed)"
fi

if [[ "$ONLY" == all || "$ONLY" == jmeter ]]; then
  echo "==> JMeter (throughput ${TP_DURATION}s + endurance ${EN_DURATION}s, headless)"
  rm -rf "$R/jmeter_html" "$R/jmeter_results.jtl"
  "$JMETER_BIN" -n -t tests/load/jmeter_plan.jmx -l "$R/jmeter_results.jtl" -e -o "$R/jmeter_html" -j "$R/jmeter.log" \
    -Jhost="$host" -Jport="$port" -Jprotocol="$proto" -Japi_key="$API_KEY" -Jqueries_csv="$PWD/tests/load/queries.csv" \
    -Jtp_threads="$TP_THREADS" -Jtp_ramp="$TP_RAMP" -Jtp_duration="$TP_DURATION" -Jen_threads="$EN_THREADS" -Jen_ramp="$EN_RAMP" -Jen_duration="$EN_DURATION" -Jen_delay="$EN_DELAY" \
    -Jjmeter.save.saveservice.output_format=csv || { echo "JMeter failed (see $R/jmeter.log)"; rc=1; }
fi

cleanup; trap - EXIT
echo "==> Summary"
python - "$R" <<'PY'
import json, sys, os, csv, collections
r = sys.argv[1]
def load(p):
    try: return json.load(open(os.path.join(r, p)))
    except Exception: return None
k = load("k6_summary.json")
if k:
    m = k["metrics"]; v = lambda n, s: (m.get(n, {}).get("values", {}) or {}).get(s)
    print(f"k6   : req={v('http_reqs','count'):.0f} p95={v('http_req_duration','p(95)'):.0f}ms failed={100*v('http_req_failed','rate'):.2f}% cache-hit p95={(v("cache_hit_ms","p(95)") or 0):.0f}ms "
          f"hit-ratio={100*(v('cache_hit_rate','rate') or 0):.1f}% sre_non_closed={v('sre_non_closed','count') or 0} throttled_hops={v('sre_throttled_hops','count') or 0} degraded_503={v('degraded_503','count') or 0} 429={v('rate_limited_429','count') or 0}")
    bad = [f"{n} {e}" for n, mm in m.items() for e, t in (mm.get("thresholds") or {}).items() if not t.get("ok", t is True)]
    print("k6 thresholds:", "ALL PASS" if not bad else "FAILED -> " + "; ".join(bad))
j = os.path.join(r, "jmeter_results.jtl")
if os.path.exists(j):
    rows = list(csv.DictReader(open(j, newline="", encoding="utf-8")))
    if rows:
        by = collections.defaultdict(list)
        for x in rows: by[x["label"]].append(x)
        for label, xs in by.items():
            t = sorted(int(x["elapsed"]) for x in xs); err = sum(x["success"] != "true" for x in xs)
            print(f"jmeter {label:12s}: n={len(xs)} p95={t[int(0.95*(len(t)-1))]}ms max={t[-1]}ms errors={err} ({100*err/len(xs):.2f}%)")
i = load("infra_during_load.json")
if i: print("infra:", json.dumps(i["summary"]), ("notes: " + "; ".join(i["notes"])) if i["notes"] else "")
print("files:", ", ".join(sorted(os.listdir(r))))
PY
exit "$rc"
