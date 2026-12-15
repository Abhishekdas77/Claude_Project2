# RCA: Latency spike outside the graph traversal itself (datastore / network / injected delay)

- **Report ID:** RCA-20261215T110417Z-2
- **Generated (UTC):** 2026-12-15T11:04:17.132196Z
- **Trigger:** SRE: circuit OPEN - serving cached/degraded responses (critical)
- **Tenants:** HOSP_A, HOSP_C, HOSP_B
- **Evidence window:** last 900 s before the trigger; source: mcp-telemetry-store repository (in-process)
- **Report writer:** template (LLM_MODE=mock: the offline mock model cannot write prose)

> **Fault injection was used during this evidence window** (SRE chaos hook; UTC: 11:03:43Z set: latency_ms=300.0, llm_429_rate=1.0, cosmos_429_rate=0.5). The incident is a drill produced on purpose, not a production outage.

## Summary

65 of 300 requests in the window were affected (31 failed, 58 latency spikes, 13 low-faithfulness; a further 0 were answered in degraded mode by the open circuit breaker). Most likely cause: **Latency spike outside the graph traversal itself (datastore / network / injected delay)** (score 0.8).

## Timeline (UTC)

| Time | Event | Trace | Detail |
|---|---|---|---|
| 2026-12-15T11:03:10.392925Z | first low-faithfulness answer | 5f32c77cc50a48b1b55865d67fc6a03f | status=insufficient_evidence latency=83.34 ms circuit=closed |
| 2026-12-15T11:03:11.977436Z | first latency spike | 95c1ea9b05184b88be78f8690711ff26 | status=verified latency=409.27 ms circuit=closed |
| 2026-12-15T11:03:50.198886Z | first failed request | c358cf34086f47998f57d9a4acb4f4b2 | status=degraded latency=326.76 ms circuit=closed |
| 2026-12-15T11:04:06.039292Z | SRE incident [medium]: SRE: throttling engaged (max_hops->1, aggressive cache) |  | load detected: cosmos_429_rate=0.10 |
| 2026-12-15T11:04:06.064343Z | first request served with SRE-capped hops | adef06ef43694c14859429de7b75eb80 | status=cached latency=33.08 ms circuit=closed |
| 2026-12-15T11:04:16.941548Z | RCA triggered by alert: SRE: circuit OPEN - serving cached/degraded responses |  |  |
| 2026-12-15T11:04:16.955678Z | SRE incident [critical]: SRE: circuit OPEN - serving cached/degraded responses |  | open threshold exceeded: cosmos_429_rate=0.30 |

## Impact

- Requests in window: 300 (pipeline requests: 109)
- Failed requests: 31; refused by the open circuit (degraded notice, by design): 0; total degraded 10.3% of requests
- Latency: median 322.3 ms, P95 400.83 ms, max 706.11 ms (spike threshold 316.0 ms)
- Low-faithfulness answers: 13
- Circuit states observed on requests: closed, open
- Patient-safety note: degraded responses carry no unverified clinical content; answers are either verified, cached-verified, or an explicit degraded notice.

## Root cause

**Latency spike outside the graph traversal itself (datastore / network / injected delay)** - a stage's latency exceeded its normal range.

- 58 request(s) at or above the 316.0 ms spike threshold (median 322.3 ms)
- dominant stage: graph_traversal_ms averaged 302.46 ms in spikes vs 15.69 ms in normal requests (+287 ms)
- query plans: in-process traversal took 2.8 ms of the 302 ms stage (1%); mean fan-out 13 candidate edges vs 17 normally
- the traversal compute is a small share of the stage, so the delay is waiting on the store or network, not an expensive plan

### Ranked hypotheses

| Rank | Hypothesis | Score | Requests | Example traces |
|---|---|---|---|---|
| 1 | Latency spike outside the graph traversal itself (datastore / network / injected delay) | 0.8 | 58 | 95c1ea9b05184b88be78f8690711ff26, 0b378bb9b56840cbae72816dc39335f2 |
| 2 | Cosmos DB throttling (HTTP 429 / RU/s exhausted) during graph retrieval | 0.48 | 31 | c358cf34086f47998f57d9a4acb4f4b2, 9e4f385ce4e94d9aa4dbffd13091e0db |
| 3 | LLM provider rate limiting (HTTP 429) on the primary model and the fallback | 0.3 | 22 | 761337074cdc41088fc0adf60243f60b, 4709d41f09644c7c81195beebfb4f318 |
| 4 | Retrieval did not cover all question entities (low context recall) | 0.01 | 1 | 65e7a7f5eb874306b1d074c7b8a1a960 |

## Evidence (trace IDs)

**1. Latency spike outside the graph traversal itself (datastore / network / injected delay)**

- 58 request(s) at or above the 316.0 ms spike threshold (median 322.3 ms)
- dominant stage: graph_traversal_ms averaged 302.46 ms in spikes vs 15.69 ms in normal requests (+287 ms)
- query plans: in-process traversal took 2.8 ms of the 302 ms stage (1%); mean fan-out 13 candidate edges vs 17 normally
- the traversal compute is a small share of the stage, so the delay is waiting on the store or network, not an expensive plan
- Trace IDs: 95c1ea9b05184b88be78f8690711ff26, 0b378bb9b56840cbae72816dc39335f2, c358cf34086f47998f57d9a4acb4f4b2, 761337074cdc41088fc0adf60243f60b, 9e4f385ce4e94d9aa4dbffd13091e0db

**2. Cosmos DB throttling (HTTP 429 / RU/s exhausted) during graph retrieval**

- 31 request(s) failed in the retrieve stage with an HTTP 429 / RequestRateTooLarge error
- first at 2026-12-15T11:03:50.198886Z
- Trace IDs: c358cf34086f47998f57d9a4acb4f4b2, 9e4f385ce4e94d9aa4dbffd13091e0db, b2ac60c0ecd24449b36f3f5f45b6e7b6, 407353dea37548498968972b615c4219, 40cc1152bfc34b6bae29152fd4e92d24

**3. LLM provider rate limiting (HTTP 429) on the primary model and the fallback**

- 22 request(s) hit a 429 from the primary model; 21 were saved by the fallback model, 1 ended degraded because the fallback failed too
- Trace IDs: 761337074cdc41088fc0adf60243f60b, 4709d41f09644c7c81195beebfb4f318, 40cc1152bfc34b6bae29152fd4e92d24, b5e7dec36ce54dd598b14e6795b86c0a, 34c58c3d012748d9aa3ff452ad4ef643

**4. Retrieval did not cover all question entities (low context recall)**

- 1 low-faithfulness request(s) with context_recall < 1
- Trace IDs: 65e7a7f5eb874306b1d074c7b8a1a960

Mean stage latency (ms), normal vs spike requests:

| Stage | Normal | Spike |
|---|---|---|
| cache_lookup_ms | 7.9 | 7.96 |
| graph_traversal_ms | 15.69 | 302.46 |
| guard_ms | 3.44 | 4.31 |
| llm_synthesis_ms | 5.26 | 3.87 |
| mcp_calls_ms | 2.29 | 2.24 |
| verification_ms | 4.51 | 3.82 |

SRE incidents: INC-sre-throttle-1797332646-1 [medium] SRE: throttling engaged (max_hops->1, aggressive cache); INC-sre-transition-1797332656-2 [critical] SRE: circuit OPEN - serving cached/degraded responses

## Contributing factors

- Cosmos DB throttling (HTTP 429 / RU/s exhausted) during graph retrieval (score 0.48; traces c358cf34086f47998f57d9a4acb4f4b2, 9e4f385ce4e94d9aa4dbffd13091e0db)
- LLM provider rate limiting (HTTP 429) on the primary model and the fallback (score 0.3; traces 761337074cdc41088fc0adf60243f60b, 4709d41f09644c7c81195beebfb4f318)
- Retrieval did not cover all question entities (low context recall) (score 0.01; traces 65e7a7f5eb874306b1d074c7b8a1a960)

## Remediation steps

1. Check Cosmos / network latency and throttling metrics for the retrieval path
2. Inspect the stage's dependency health and recent deploys / config changes
3. Let the SRE breaker keep max_hops at 1 while it lasts
4. Raise Cosmos RU/s (or enable autoscale) on the graph containers for the affected tenants
5. Keep the SRE circuit breaker engaged until retrieval errors stop; serve cached answers meanwhile
6. Check hot partitions: one tenant's burst should not exhaust shared RU/s
7. Raise the deployment's TPM/RPM quota or add a second deployment/region behind the router
8. Keep SRE fallback routing on (prefer_fallback) until the primary's 429 rate drops below the warn threshold

## Prevention actions

- Add dependency-latency SLOs for the graph store
- Alert on per-stage P95, not only end-to-end latency
- Alert on Cosmos 429 rate and normalized RU consumption > 70% before the breaker has to open
- Load-test at target concurrency (k6) with RU headroom checks; add client-side retry-after backoff
- Token-bucket the LLM client (respect Retry-After); budget tokens per tenant
- Increase semantic-cache hit rate (fewer LLM calls) and keep the token-reduction KPI >= 40%
