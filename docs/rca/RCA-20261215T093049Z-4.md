# RCA: Cosmos DB throttling (HTTP 429 / RU/s exhausted) during graph retrieval

- **Report ID:** RCA-20261215T093049Z-4
- **Generated (UTC):** 2026-12-15T09:30:49.389237Z
- **Trigger:** SRE: circuit CLOSED - recovered (low)
- **Tenants:** HOSP_A, HOSP_B
- **Evidence window:** last 900 s before the trigger; source: mcp-telemetry-store (MCP)
- **Report writer:** template (LLM_MODE=mock: the offline mock model cannot write prose)

> **Fault injection was used during this evidence window** (SRE chaos hook; UTC: 09:30:25Z set: latency_ms=600.0, mcp_timeout_rate=0.5; 09:30:30Z set: llm_429_rate=1.0; 09:30:30Z set: cosmos_429_rate=1.0; 09:30:30Z cleared). The incident is a drill produced on purpose, not a production outage.

## Summary

20 of 32 requests in the window were affected (9 failed, 6 latency spikes, 2 low-faithfulness; a further 2 were answered in degraded mode by the open circuit breaker). Most likely cause: **Cosmos DB throttling (HTTP 429 / RU/s exhausted) during graph retrieval** (score 0.45).

## Timeline (UTC)

| Time | Event | Trace | Detail |
|---|---|---|---|
| 2026-12-15T09:30:26.093579Z | SRE incident [medium]: SRE: throttling engaged (max_hops->1, aggressive cache) |  | load detected: p95_latency=617ms |
| 2026-12-15T09:30:26.108626Z | first latency spike | 2eb4a2a2cfcb4473b780444c0f6473c7 | status=verified latency=846.06 ms circuit=closed |
| 2026-12-15T09:30:26.108626Z | first MCP fallback | 2eb4a2a2cfcb4473b780444c0f6473c7 | status=verified latency=846.06 ms circuit=closed |
| 2026-12-15T09:30:26.973855Z | first request served with SRE-capped hops | e3a2f50b4c5d4a37af403219b49fda72 | status=verified latency=848.31 ms circuit=closed |
| 2026-12-15T09:30:27.832600Z | first low-faithfulness answer | e9e644ebdccb4772b3eed42628607062 | status=partial latency=847.35 ms circuit=closed |
| 2026-12-15T09:30:30.541320Z | first failed request | baac46a5d9dd450e960862d0fd6130ac | status=degraded latency=12.71 ms circuit=closed |
| 2026-12-15T09:30:30.766533Z | SRE incident [critical]: SRE: circuit OPEN - serving cached/degraded responses |  | open threshold exceeded: cosmos_429_rate=0.32 |
| 2026-12-15T09:30:34.387774Z | SRE incident [low]: SRE: circuit HALF_OPEN - probing recovery |  | cooldown elapsed; admitting probe requests |
| 2026-12-15T09:30:34.452746Z | RCA triggered by alert: SRE: circuit CLOSED - recovered |  |  |
| 2026-12-15T09:30:34.453184Z | SRE incident [low]: SRE: circuit CLOSED - recovered |  | 2 probes succeeded |

## Impact

- Requests in window: 32 (pipeline requests: 32)
- Failed requests: 9; refused by the open circuit (degraded notice, by design): 2; total degraded 34.4% of requests
- Latency: median 42.8 ms, P95 848.31 ms, max 852.14 ms (spike threshold 300.0 ms)
- Low-faithfulness answers: 2
- Circuit states observed on requests: closed, half_open, open
- Patient-safety note: degraded responses carry no unverified clinical content; answers are either verified, cached-verified, or an explicit degraded notice.

## Root cause

**Cosmos DB throttling (HTTP 429 / RU/s exhausted) during graph retrieval** - retrieval requests failed with Cosmos-style 429 errors.

- 9 request(s) failed in the retrieve stage with an HTTP 429 / RequestRateTooLarge error
- first at 2026-12-15T09:30:30.541320Z

### Ranked hypotheses

| Rank | Hypothesis | Score | Requests | Example traces |
|---|---|---|---|---|
| 1 | Cosmos DB throttling (HTTP 429 / RU/s exhausted) during graph retrieval | 0.45 | 9 | baac46a5d9dd450e960862d0fd6130ac, 04beff70da744aba9ed1f594b31cfa4d |
| 2 | Latency spike outside the graph traversal itself (datastore / network / injected delay) | 0.27 | 6 | 2eb4a2a2cfcb4473b780444c0f6473c7, e3a2f50b4c5d4a37af403219b49fda72 |
| 3 | LLM provider rate limiting (HTTP 429) on the primary model | 0.23 | 5 | e9d180a7ea9949afbd1ddaaeee8fe70c, 0f599dfea6a849cb9f6e8063ebcc42af |
| 4 | mcp-clinical-terminology tool timeouts forced the local-resolver fallback | 0.15 | 5 | 2eb4a2a2cfcb4473b780444c0f6473c7, e3a2f50b4c5d4a37af403219b49fda72 |
| 5 | SRE hop reduction (max_hops 3->1) lowered evidence coverage and faithfulness | 0.08 | 2 | e9e644ebdccb4772b3eed42628607062, 3f7bb0215e5d4a94bd8267639fb91c2f |

## Evidence (trace IDs)

**1. Cosmos DB throttling (HTTP 429 / RU/s exhausted) during graph retrieval**

- 9 request(s) failed in the retrieve stage with an HTTP 429 / RequestRateTooLarge error
- first at 2026-12-15T09:30:30.541320Z
- Trace IDs: baac46a5d9dd450e960862d0fd6130ac, 04beff70da744aba9ed1f594b31cfa4d, 82c161fcc41e4228b77c180f2cab5a5a, 4aacbabdf22f4704bc6e60f1f14d381b, 6481fa57633f447f90fd7df65ab497f0

**2. Latency spike outside the graph traversal itself (datastore / network / injected delay)**

- 6 request(s) at or above the 300.0 ms spike threshold (median 42.8 ms)
- dominant stage: graph_traversal_ms averaged 613.33 ms in spikes vs 31.4 ms in normal requests (+582 ms)
- query plans: in-process traversal took 1.3 ms of the 613 ms stage (0%); mean fan-out 14 candidate edges vs 29 normally
- the traversal compute is a small share of the stage, so the delay is waiting on the store or network, not an expensive plan
- Trace IDs: 2eb4a2a2cfcb4473b780444c0f6473c7, e3a2f50b4c5d4a37af403219b49fda72, e9e644ebdccb4772b3eed42628607062, 7c86d2dc5f264af4b503a578d3c13df2, e86c1036963947519fe1d317e4b8cf9d

**3. LLM provider rate limiting (HTTP 429) on the primary model**

- 5 request(s) hit a 429 from the primary model; 5 were saved by the fallback model, 0 ended degraded because the fallback failed too
- Trace IDs: e9d180a7ea9949afbd1ddaaeee8fe70c, 0f599dfea6a849cb9f6e8063ebcc42af, 3e35b9847f97413f970af152118335c0, d335da2ae451408393dbef846656eb29, 3f7bb0215e5d4a94bd8267639fb91c2f

**4. mcp-clinical-terminology tool timeouts forced the local-resolver fallback**

- 5 request(s) fell back to the local resolver after the MCP call failed (timeout)
- Trace IDs: 2eb4a2a2cfcb4473b780444c0f6473c7, e3a2f50b4c5d4a37af403219b49fda72, e9e644ebdccb4772b3eed42628607062, 7c86d2dc5f264af4b503a578d3c13df2, 424dc8ebe63146c3b4248682bb20793e

**5. SRE hop reduction (max_hops 3->1) lowered evidence coverage and faithfulness**

- 2 low-faithfulness request(s) ran with fewer hops than requested (SRE throttling)
- Trace IDs: e9e644ebdccb4772b3eed42628607062, 3f7bb0215e5d4a94bd8267639fb91c2f

Mean stage latency (ms), normal vs spike requests:

| Stage | Normal | Spike |
|---|---|---|
| cache_lookup_ms | 0.01 | 0.0 |
| graph_traversal_ms | 31.4 | 613.33 |
| guard_ms | 1.02 | 1.12 |
| llm_synthesis_ms | 4.02 | 4.18 |
| mcp_calls_ms | 0.82 | 167.91 |
| verification_ms | 6.7 | 6.01 |

SRE incidents: INC-sre-throttle-1797327026-1 [medium] SRE: throttling engaged (max_hops->1, aggressive cache); INC-sre-transition-1797327030-2 [critical] SRE: circuit OPEN - serving cached/degraded responses; INC-sre-transition-1797327034-3 [low] SRE: circuit HALF_OPEN - probing recovery; INC-sre-transition-1797327034-4 [low] SRE: circuit CLOSED - recovered

## Contributing factors

- Latency spike outside the graph traversal itself (datastore / network / injected delay) (score 0.27; traces 2eb4a2a2cfcb4473b780444c0f6473c7, e3a2f50b4c5d4a37af403219b49fda72)
- LLM provider rate limiting (HTTP 429) on the primary model (score 0.23; traces e9d180a7ea9949afbd1ddaaeee8fe70c, 0f599dfea6a849cb9f6e8063ebcc42af)
- mcp-clinical-terminology tool timeouts forced the local-resolver fallback (score 0.15; traces 2eb4a2a2cfcb4473b780444c0f6473c7, e3a2f50b4c5d4a37af403219b49fda72)
- SRE hop reduction (max_hops 3->1) lowered evidence coverage and faithfulness (score 0.08; traces e9e644ebdccb4772b3eed42628607062, 3f7bb0215e5d4a94bd8267639fb91c2f)

## Remediation steps

1. Raise Cosmos RU/s (or enable autoscale) on the graph containers for the affected tenants
2. Keep the SRE circuit breaker engaged until retrieval errors stop; serve cached answers meanwhile
3. Check hot partitions: one tenant's burst should not exhaust shared RU/s
4. Check Cosmos / network latency and throttling metrics for the retrieval path
5. Inspect the stage's dependency health and recent deploys / config changes
6. Let the SRE breaker keep max_hops at 1 while it lasts
7. Raise the deployment's TPM/RPM quota or add a second deployment/region behind the router
8. Keep SRE fallback routing on (prefer_fallback) until the primary's 429 rate drops below the warn threshold

## Prevention actions

- Alert on Cosmos 429 rate and normalized RU consumption > 70% before the breaker has to open
- Load-test at target concurrency (k6) with RU headroom checks; add client-side retry-after backoff
- Add dependency-latency SLOs for the graph store
- Alert on per-stage P95, not only end-to-end latency
- Token-bucket the LLM client (respect Retry-After); budget tokens per tenant
- Increase semantic-cache hit rate (fewer LLM calls) and keep the token-reduction KPI >= 40%
