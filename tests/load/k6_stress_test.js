// k6 stress test for the Healthcare Graph RAG API.
//
//   k6 run -e BASE_URL=https://<fqdn> -e API_KEY=<admin key> tests/load/k6_stress_test.js            # full: 50 -> 500 -> 1000 VUs, spike, ramp down (~13 min)
//   k6 run -e PROFILE=smoke -e BASE_URL=http://127.0.0.1:8000 -e API_KEY=... tests/load/k6_stress_test.js   # ~1 min, 20 VUs max
//
// Env: BASE_URL, API_KEY (or API_KEYS=k1,k2,... to spread per-key rate limits), PROFILE=full|smoke, VU_SCALE, TIME_SCALE, SPIKE_VUS, THINK_S,
//      REPEAT_RATIO (share of requests drawn from a small hot set => Redis cache hits), UNIQUE_RATIO (share made unique => cache misses), RESULTS_DIR.
// NOTE: the API rate-limits per key (RATE_LIMIT_PER_MIN, default 120). At 1000 VUs raise it on the deployment, or supply several keys.
import http from 'k6/http';
import { check, sleep, fail } from 'k6';
import { Trend, Counter, Rate } from 'k6/metrics';
import { SharedArray } from 'k6/data';

const BASE = (__ENV.BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const KEYS = (__ENV.API_KEYS || __ENV.API_KEY || '').split(',').map((s) => s.trim()).filter(Boolean);
const SMOKE = (__ENV.PROFILE || 'full') === 'smoke';
const VU_SCALE = Number(__ENV.VU_SCALE || (SMOKE ? 0.02 : 1));          // 1000 VUs -> 20 in smoke
const TIME_SCALE = Number(__ENV.TIME_SCALE || (SMOKE ? 0.1 : 1));
const SPIKE_VUS = Number(__ENV.SPIKE_VUS || 1500);
const THINK_S = Number(__ENV.THINK_S || 1);
const REPEAT_RATIO = Number(__ENV.REPEAT_RATIO || 0.5);                 // hot-set draws: the repeated queries that exercise Redis
const UNIQUE_RATIO = Number(__ENV.UNIQUE_RATIO || 0.1);                 // forced-novel queries: keep some traffic on the full retrieval path
const HOT_N = 8;
const RESULTS_DIR = __ENV.RESULTS_DIR || 'tests/load/results';

const QUERIES = new SharedArray('golden', () => JSON.parse(open('./queries.json')));
const HOT = new SharedArray('hot', () => {   // 3 single-hop, 3 two-hop, 2 three-hop, spread over tenants
  const all = JSON.parse(open('./queries.json')), pick = [];
  for (const [hops, n] of [[1, 3], [2, 3], [3, 2]]) pick.push(...all.filter((q) => q.hops === hops).slice(0, n));
  return pick.slice(0, HOT_N);
});
const DRUGS = ['warfarin', 'amiodarone', 'clopidogrel', 'omeprazole', 'fluconazole', 'apixaban', 'rifampin', 'simvastatin'];

// ---------------------------------------------------------------- stages
const S = (n) => Math.max(1, Math.round(n * VU_SCALE));
const T = (s) => `${Math.max(2, Math.round(s * TIME_SCALE))}s`;
const stages = [
  { duration: T(60), target: S(50) },       // warm-up to 50 (fills caches, loads the model path)
  { duration: T(60), target: S(50) },
  { duration: T(120), target: S(500) },     // ramp to 500
  { duration: T(120), target: S(500) },
  { duration: T(120), target: S(1000) },    // ramp to the 1000-VU KPI load
  { duration: T(180), target: S(1000) },    // hold: the P95 < 2500 ms KPI is judged here
  { duration: T(10), target: S(SPIKE_VUS) },  // spike
  { duration: T(60), target: S(SPIKE_VUS) },
  { duration: T(30), target: S(1000) },     // recover
  { duration: T(60), target: S(1000) },
  { duration: T(90), target: 0 },           // ramp down
];

export const options = {
  scenarios: { stress: { executor: 'ramping-vus', startVUs: 0, stages, gracefulRampDown: '30s', gracefulStop: '30s' } },
  thresholds: {
    http_req_duration: ['p(95)<2500'],
    http_req_failed: ['rate<0.01'],
    cache_hit_ms: ['p(95)<400'],                       // cache-hit latency KPI
    citations_ok: ['rate>0.99'],                       // answered queries must carry citations
  },
  summaryTrendStats: ['avg', 'min', 'med', 'p(90)', 'p(95)', 'p(99)', 'max'],
  noConnectionReuse: false,
  userAgent: 'k6-hcrag-stress/1.0',
};

// ---------------------------------------------------------------- custom metrics
const cacheHitMs = new Trend('cache_hit_ms', true);
const cacheMissMs = new Trend('cache_miss_ms', true);
const cacheHitRate = new Rate('cache_hit_rate');
const citationsOk = new Rate('citations_ok');
const sreNonClosed = new Counter('sre_non_closed');       // X-SRE-State != closed (circuit open / half_open)
const sreOpen = new Counter('sre_open');
const sreHalfOpen = new Counter('sre_half_open');
const sreThrottledHops = new Counter('sre_throttled_hops');   // X-Max-Hops < hops requested: SRE capped the traversal
const degraded503 = new Counter('degraded_503');
const rateLimited429 = new Counter('rate_limited_429');
const unexpectedRefusal = new Counter('unexpected_refusal');
const noEvidence = new Counter('insufficient_evidence');   // legitimate 200 answers with no verifiable entity (6 of the 40 golden questions on the synthetic corpus)
const hopsServed = { 1: new Counter('served_1_hop'), 2: new Counter('served_2_hop'), 3: new Counter('served_3_hop') };

export function setup() {
  if (!KEYS.length) fail('set -e API_KEY=<key> (or API_KEYS=k1,k2)');
  const h = http.get(`${BASE}/health`, { timeout: '20s' });
  if (h.status !== 200) fail(`GET ${BASE}/health -> ${h.status} ${String(h.body).slice(0, 160)}`);
  const me = http.get(`${BASE}/me`, { headers: { 'X-API-Key': KEYS[0] } });
  if (me.status !== 200) fail(`API key rejected by /me -> ${me.status}`);
  const tenants = me.json('tenants');
  console.log(`target ${BASE}: ${JSON.stringify(h.json())}; key tenants ${tenants}; profile ${SMOKE ? 'smoke' : 'full'}`);
  return { startedAt: new Date().toISOString(), tenants };
}

function pickQuery() {
  const r = Math.random();
  if (r < REPEAT_RATIO) return { ...HOT[Math.floor(Math.random() * HOT.length)], kind: 'hot' };
  const q = QUERIES[Math.floor(Math.random() * QUERIES.length)];
  if (r > 1 - UNIQUE_RATIO) {   // novel text AND a different entity: defeats the semantic cache so the retrieval path stays loaded
    const d = DRUGS[Math.floor(Math.random() * DRUGS.length)];
    return { ...q, query: `${q.query} Also compare with ${d} (reference ${Math.random().toString(36).slice(2, 8)}).`, kind: 'unique' };
  }
  return { ...q, kind: 'golden' };
}

export default function () {
  const q = pickQuery();
  const key = KEYS[(__VU + __ITER) % KEYS.length];
  const res = http.post(`${BASE}/query`, JSON.stringify({ query: q.query, tenant_id: q.tenant, max_hops: q.hops }), {
    headers: { 'Content-Type': 'application/json', 'X-API-Key': key },
    timeout: '30s',
    tags: { name: 'POST /query', hops: String(q.hops), kind: q.kind, tenant: q.tenant },
  });

  const cacheHdr = res.headers['X-Cache'] || '';
  const sre = (res.headers['X-Sre-State'] || res.headers['X-SRE-State'] || '').toLowerCase();
  const maxHops = Number(res.headers['X-Max-Hops'] || NaN);
  const hit = cacheHdr === 'HIT';

  if (res.status === 429) rateLimited429.add(1);
  if (res.status === 503) degraded503.add(1);
  if (sre && sre !== 'closed') { sreNonClosed.add(1); (sre === 'open' ? sreOpen : sreHalfOpen).add(1); }
  if (!Number.isNaN(maxHops) && maxHops < q.hops) sreThrottledHops.add(1);

  let body = null;
  if (res.status === 200) { try { body = res.json(); } catch (e) { body = null; } }
  const answered = body && (body.status === 'verified' || body.status === 'cached' || body.status === 'partial');   // these must carry citations
  if (body && body.status === 'insufficient_evidence') noEvidence.add(1);
  if (body && body.status === 'refused') unexpectedRefusal.add(1);   // benign golden questions must not trip the guard

  if (res.status === 200) {
    (hit ? cacheHitMs : cacheMissMs).add(res.timings.duration, { hops: String(q.hops) });
    cacheHitRate.add(hit);
    if (!Number.isNaN(maxHops) && hopsServed[maxHops]) hopsServed[maxHops].add(1);
  }
  if (answered) citationsOk.add(Array.isArray(body.citations) && body.citations.length > 0);

  check(res, {
    'status 200': (r) => r.status === 200,
    'valid status': () => !!answered || (body && body.status === 'insufficient_evidence'),
    'has citations': () => !answered || (Array.isArray(body.citations) && body.citations.length > 0),
    'SRE headers present': (r) => r.status === 429 || (!!r.headers['X-Cache'] && !!(r.headers['X-Sre-State'] || r.headers['X-SRE-State']) && !Number.isNaN(maxHops)),
  }, { hops: String(q.hops), cache: hit ? 'HIT' : 'MISS', sre: sre || 'unknown' });

  sleep(THINK_S * (0.5 + Math.random()));
}

// ---------------------------------------------------------------- report
const fmt = (v, d = 1) => (v === undefined || v === null || Number.isNaN(v) ? '–' : Number(v).toFixed(d));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function html(data) {
  const m = data.metrics, rows = [];
  for (const [name, mm] of Object.entries(m)) {
    const v = mm.values || {};
    if (mm.type === 'trend') rows.push(`<tr><td>${esc(name)}</td><td>trend</td><td>${fmt(v.avg)}</td><td>${fmt(v.med)}</td><td>${fmt(v['p(90)'])}</td><td><b>${fmt(v['p(95)'])}</b></td><td>${fmt(v['p(99)'])}</td><td>${fmt(v.max)}</td></tr>`);
    else if (mm.type === 'counter') rows.push(`<tr><td>${esc(name)}</td><td>counter</td><td colspan="6">${fmt(v.count, 0)} (${fmt(v.rate, 2)}/s)</td></tr>`);
    else if (mm.type === 'rate') rows.push(`<tr><td>${esc(name)}</td><td>rate</td><td colspan="6">${fmt(100 * v.rate, 2)}%  (${v.passes} pass / ${v.fails} fail)</td></tr>`);
  }
  const th = [];
  for (const [name, mm] of Object.entries(m)) for (const [expr, ok] of Object.entries(mm.thresholds || {})) th.push(`<tr class="${ok ? 'ok' : 'bad'}"><td>${esc(name)}</td><td>${esc(expr)}</td><td>${ok ? 'PASS' : 'FAIL'}</td></tr>`);
  const allOk = !th.some((r) => r.includes('class="bad"'));
  const c = (n) => (m[n] ? m[n].values.count || 0 : 0);
  const kpi = [['requests', fmt(c('http_reqs'), 0)], ['peak VUs', fmt(m.vus_max && m.vus_max.values.max, 0)], ['req/s', fmt(m.http_reqs && m.http_reqs.values.rate)],
    ['cache hit ratio', fmt(m.cache_hit_rate && 100 * m.cache_hit_rate.values.rate) + '%'], ['SRE non-closed responses', c('sre_non_closed')], ['SRE throttled-hops responses', c('sre_throttled_hops')],
    ['503 degraded', c('degraded_503')], ['429 rate limited', c('rate_limited_429')], ['unexpected refusals', c('unexpected_refusal')]];
  return `<!doctype html><meta charset="utf-8"><title>k6 report</title><style>body{font:14px system-ui;margin:24px;color:#0f172a}table{border-collapse:collapse;margin:12px 0}td,th{border:1px solid #e2e8f0;padding:4px 10px;text-align:left}
  th{background:#f8fafc}.ok td:last-child{color:#15803d;font-weight:700}.bad td:last-child{color:#b91c1c;font-weight:700}.k{display:inline-block;margin:4px 10px 4px 0;padding:8px 14px;border:1px solid #e2e8f0;border-radius:10px}.k b{display:block;font-size:20px}
  h1 span{padding:2px 12px;border-radius:999px;font-size:14px;background:${allOk ? '#dcfce7' : '#fee2e2'};color:${allOk ? '#15803d' : '#b91c1c'}}</style>
  <h1>k6 stress test <span>${allOk ? 'ALL THRESHOLDS PASSED' : 'THRESHOLDS FAILED'}</span></h1>
  <p>${esc(BASE)} · profile ${SMOKE ? 'smoke' : 'full'} · ${esc(new Date().toISOString())} · duration ${fmt(data.state.testRunDurationMs / 1000, 0)} s</p>
  ${kpi.map(([k, v]) => `<div class="k">${esc(k)}<b>${esc(v)}</b></div>`).join('')}
  <h2>Thresholds</h2><table><tr><th>metric</th><th>condition</th><th>result</th></tr>${th.join('')}</table>
  <h2>Metrics (ms for trends)</h2><table><tr><th>metric</th><th>type</th><th>avg</th><th>med</th><th>p90</th><th>p95</th><th>p99</th><th>max</th></tr>${rows.join('')}</table>`;
}

export function handleSummary(data) {
  const p95 = data.metrics.http_req_duration && data.metrics.http_req_duration.values['p(95)'];
  const hit95 = data.metrics.cache_hit_ms && data.metrics.cache_hit_ms.values['p(95)'];
  const failed = data.metrics.http_req_failed && data.metrics.http_req_failed.values.rate;
  const text = `\n  k6 summary  p95=${fmt(p95, 0)} ms  cache-hit p95=${fmt(hit95, 0)} ms  failed=${fmt(100 * failed, 2)}%  ` +
    `hit-ratio=${fmt(100 * (data.metrics.cache_hit_rate || { values: { rate: NaN } }).values.rate)}%  sre_non_closed=${(data.metrics.sre_non_closed || { values: { count: 0 } }).values.count}  ` +
    `degraded_503=${(data.metrics.degraded_503 || { values: { count: 0 } }).values.count}  429=${(data.metrics.rate_limited_429 || { values: { count: 0 } }).values.count}\n`;
  return { [`${RESULTS_DIR}/k6_summary.json`]: JSON.stringify(data, null, 2), [`${RESULTS_DIR}/k6_report.html`]: html(data), stdout: text };
}
