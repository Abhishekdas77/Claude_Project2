# Azure deployment

## Status

<!-- DEPLOYED:START -->
- **NOT DEPLOYED YET.** `infra/deploy_azure.sh` has only been exercised with `DRY_RUN=1` (control flow and the `az` calls it would make). It has never run against a real subscription, so the `az` flags are unverified against a live CLI.
  The script fills in this block (URLs, image, resource names) when it succeeds.
<!-- DEPLOYED:END -->

## Architecture

```mermaid
flowchart LR
  user[Browser / k6 / JMeter] -->|HTTPS| ing[Container Apps ingress]
  subgraph CAE[Container Apps environment + Log Analytics]
    ing --> app["hcrag-api: 1-10 replicas, 2 CPU / 4 GiB, 2 uvicorn workers"]
    app -->|redis://, internal TCP| redis[hcrag-redis]
    job[hcrag-ingest job] -.one-off.-> cosmos
  end
  acr[(ACR)] -->|AcrPull via managed identity| app
  kv[(Key Vault, optional)] -->|secret references| app
  app --> cosmos[(Cosmos DB<br/>/hospital_tenant_id)]
  app --> blob[(Blob: raw-docs, graph-snapshots)]
  app -.telemetry.-> ai[Application Insights, optional]
```

## Run it

Prerequisites: Azure CLI (`az login`), Contributor on the subscription (Owner or User Access Administrator for the role assignments), an existing Cosmos DB (NoSQL) account and Storage account.

```bash
export SUBSCRIPTION_ID=<id> LOCATION=eastus
export COSMOS_ACCOUNT=<name> COSMOS_RG=<rg> STORAGE_ACCOUNT=<name> STORAGE_RG=<rg>
export API_KEYS="ops=$(openssl rand -hex 16):admin:*,viewer=$(openssl rand -hex 16):user:HOSP_A"   # save these; first deploy only
export KEYVAULT_NAME=<globally-unique-name>        # optional: secrets become Key Vault references
infra/deploy_azure.sh                              # or: DRY_RUN=1 infra/deploy_azure.sh
```

Steps (`--only <step>` runs one): `infra` (RG, ACR, identity, Log Analytics, environment, Key Vault, Redis) -> `image` (`az acr build`) -> `data` (Cosmos containers, then ingestion with `BACKEND=azure` as a Container Apps job) -> `app` -> `smoke` -> `docs`.
Re-running is safe: every resource is checked before creation, and an existing `api-keys` secret is kept when `API_KEYS` is unset.

| Setting | Default | Why |
|---|---|---|
| CPU / memory | 2.0 / 4Gi | 2 workers, each loading bge-base (~0.45 GB) + torch + the index |
| Replicas | 1-10 | min 1 avoids a cold start loading the model |
| Autoscale | HTTP, 50 concurrent requests/replica | `HTTP_CONCURRENCY` |
| Redis | internal Container App | Azure Cache for Redis Basic takes 15-30 min to provision; `REDIS_MODE=managed` waits up to `REDIS_WAIT_MIN` and falls back |
| LLM | `LLM_MODE=mock` unless `OPENAI_API_KEY` or `AZURE_OPENAI_*` is set | |

## Things only you can do / known limits

- **Login and permissions:** `az login`; role assignments (AcrPull, Key Vault Secrets User) need Owner or User Access Administrator. The script prints the exact fix for the common errors (provider not registered, quota, region, policy, ACR Tasks disabled).
- **Quota:** Container Apps vCPU quota is per region; new/trial subscriptions can be too low for 10 x 2 vCPU. Lower `MAX_REPLICAS`/`CPU` or request an increase.
- **Cosmos vector search:** if the account lacks `EnableNoSQLVectorSearch` the app uses client-side vector search. `ENABLE_COSMOS_VECTOR=1` changes the existing account (the script preserves its other capabilities).
- **Cosmos `embeddings` container** is created by `scripts.ingest` (only create-time can attach the vector policy), with the same `/hospital_tenant_id` key.
- **Per-replica state:** the SRE circuit breaker, chaos switch, rolling KPIs and rate limiter live in each worker/replica. Dashboards and "Inject chaos" reflect one worker; the semantic cache is shared only through Redis.
- **Redis app has no auth/persistence** (internal-only cache). Use `REDIS_MODE=managed` or `existing` for TLS + auth.
- Secrets passed as CLI arguments are briefly visible in the local process list; use Key Vault mode on shared machines.
- Load tests (`tests/load`) should target the FQDN above once deployed.

## Load testing the live deployment

Files: `tests/load/k6_stress_test.js`, `tests/load/jmeter_plan.jmx`, `scripts/run_load_tests.sh`, `scripts/load_infra_probe.py`; queries come from the golden set (`python -m scripts.make_load_data`).

**Before the run**
1. The API limits each key to `RATE_LIMIT_PER_MIN` requests/min per replica (default 120), so 1000 VUs would mostly see HTTP 429. Redeploy with a high limit for the test and restore it afterwards:
   `RATE_LIMIT_PER_MIN=1000000 infra/deploy_azure.sh --only app`
2. Optional: `MIN_REPLICAS=2` so the first ramp is not dominated by scale-out; the CPU quota must allow `MAX_REPLICAS x 2 vCPU`.
3. Install k6 (>= 0.54) and JMeter 5.6.x (Java 17+). Use an **admin** key (the probe reads `/telemetry/summary` and `/sre/status`).

**Full run (k6 ~13 min, then JMeter throughput 10 min + endurance 25 min, about 50 min in total)**
```bash
export BASE_URL=https://<fqdn>            # from the deployment block above, no trailing slash
export API_KEY=<admin key>
export AZ_RESOURCE_GROUP=rg-hcrag AZ_APP_NAME=hcrag-api          # replica counts (needs az login)
export COSMOS_ACCOUNT=<account> COSMOS_RG=<rg>                    # Cosmos RU / 429 metrics
scripts/run_load_tests.sh
```
Shorter variants: `ONLY=k6 scripts/run_load_tests.sh`, `EN_DURATION=1200 ONLY=jmeter scripts/run_load_tests.sh`, `PROFILE=smoke ...` (about 2 min sanity check).
Run k6 alone: `k6 run -e BASE_URL=$BASE_URL -e API_KEY=$API_KEY tests/load/k6_stress_test.js`.

**Outputs** (`tests/load/results/`): `k6_summary.json`, `k6_report.html`, `jmeter_results.jtl`, `jmeter_html/index.html`, `infra_during_load.json` (server-side P95, cache stats, SRE state, replica count, Cosmos normalized-RU peak and 429s). The script ends with a one-screen summary: paste that, plus the thresholds line, back for analysis.

**How to read it**
- k6 exits 99 if a threshold fails: `http_req_duration p(95)<2500`, `http_req_failed rate<0.01`, `cache_hit_ms p(95)<400`, `citations_ok rate>0.99`.
- `sre_non_closed`, `sre_throttled_hops` and `degraded_503` count responses carrying `X-SRE-State != closed`, `X-Max-Hops` below the requested hops, and HTTP 503. HTTP 503 counts as a failed request in `http_req_failed`.
- Six of the 40 golden questions legitimately return `insufficient_evidence` (200, no citations) on the synthetic corpus; the checks allow that.
- Local smoke run (not representative): load generator, API and mock LLM shared one machine.
