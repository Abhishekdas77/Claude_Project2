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
