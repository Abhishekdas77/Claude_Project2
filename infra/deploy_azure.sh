#!/usr/bin/env bash
# Idempotent Azure deployment: RG, ACR, Log Analytics, Container Apps env, Redis, (Key Vault), image build, ingest, app, smoke test.
#
#   export SUBSCRIPTION_ID=...  LOCATION=eastus  COSMOS_ACCOUNT=...  COSMOS_RG=...  STORAGE_ACCOUNT=...  STORAGE_RG=...
#   export API_KEYS='ops=<16+ chars>:admin:*,viewer=<16+ chars>:user:HOSP_A'      # first deploy only (kept afterwards if unset)
#   infra/deploy_azure.sh                 # everything
#   infra/deploy_azure.sh --only app      # one step: infra | image | data | app | smoke | docs
#   DRY_RUN=1 infra/deploy_azure.sh       # print the az calls, change nothing (works without the az CLI)
#
# Reads (all optional unless marked):  PREFIX(hcrag) LOCATION(eastus) RESOURCE_GROUP ACR_NAME LAW_NAME CAE_NAME APP_NAME IMAGE_TAG
#   EXISTING DATA — COSMOS_ACCOUNT+COSMOS_RG (or COSMOS_ENDPOINT+COSMOS_KEY), STORAGE_ACCOUNT+STORAGE_RG (or AZURE_STORAGE_CONNECTION_STRING)  [required]
#   REDIS_MODE=containerapp|managed|existing (REDIS_URL)   KEYVAULT_NAME (set => secrets are Key Vault references)
#   LLM: OPENAI_API_KEY | AZURE_OPENAI_ENDPOINT+AZURE_OPENAI_API_KEY (else LLM_MODE=mock)   CREATE_APPINSIGHTS=1
#   INGEST_MODE=job|local|skip (job)   CPU(2.0) MEMORY(4Gi) MIN_REPLICAS(1) MAX_REPLICAS(10) HTTP_CONCURRENCY(50) WEB_CONCURRENCY(2)
set -Eeuo pipefail
cd "$(dirname "$0")/.."

# ------------------------------------------------------------------ helpers
log()  { printf '\033[1;34m==>\033[0m %s\n' "$*" >&2; }
warn() { printf '\033[1;33mWARN:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }
DRY_RUN="${DRY_RUN:-0}"
ERRF="$(mktemp)"; trap 'rm -f "$ERRF"' EXIT

if [[ "$DRY_RUN" == 1 ]]; then   # exercise the control flow offline: reads ("show"/"exists") say "absent", everything else succeeds
  az() {
    printf '    [dry-run] az %s\n' "$*" >&2
    case "$1" in provider) echo Registered; return 0;; account|config|extension|ad) echo "00000000-dry-run"; return 0;; esac
    case " $* " in *partitionKey*) echo /hospital_tenant_id; return 0;; *--query*) echo "dry-run-value"; return 0;; esac
    case " $* " in *" show "*|*" exists "*|*" list "*) return 1;; esac
    echo "dry-run-value"
  }
fi

# Map the common Azure failures to what the operator must actually do.
explain() {
  local e="$1"
  case "$e" in
    *MissingSubscriptionRegistration*|*SubscriptionNotRegistered*|*"not registered for"*) warn "A resource provider is not registered. Run: az provider register --namespace <Microsoft.App|Microsoft.ContainerRegistry|Microsoft.OperationalInsights|Microsoft.Cache|Microsoft.KeyVault> --wait   (needs Contributor on the subscription)";;
    *AuthorizationFailed*|*"does not have authorization"*|*Forbidden*|*"Insufficient privileges"*) warn "Permission denied. You need Contributor (or Owner) on the subscription/RG; role assignments (AcrPull, Key Vault Secrets User) need Owner or User Access Administrator.";;
    *QuotaExceeded*|*"exceeds quota"*|*"Quota"*|*"maximum number of"*) warn "Quota hit. Request an increase (Portal > Subscriptions > Usage + quotas) or choose another LOCATION / lower CPU, MEMORY and MAX_REPLICAS. Container Apps default is 100 vCPU per region per subscription; free/trial subscriptions are much lower.";;
    *LocationNotAvailableForResourceType*|*"not available in location"*|*"InvalidLocation"*|*"not supported in"*) warn "Region cannot host this resource. Pick another LOCATION (eastus, westeurope, northeurope, westus2, centralus are the safest for Container Apps) and re-run.";;
    *RequestDisallowedByPolicy*) warn "An Azure Policy blocks this resource (often allowed-regions or required-tags). Ask the subscription admin for an exemption or use an allowed LOCATION.";;
    *TasksOperationsNotAllowed*|*"ACR Tasks"*|*"not supported for"*"Tasks"*) warn "ACR Tasks (az acr build) is disabled for this subscription (common on free/student offers). The script falls back to a local docker build + push when docker exists.";;
    *"already exists"*|*NameUnavailable*|*"is already taken"*|*AlreadyInUse*) warn "A globally-unique name (ACR / Key Vault / Redis) is taken. Set ACR_NAME / KEYVAULT_NAME / REDIS_NAME to something unique.";;
    *"az login"*|*"Please run 'az login'"*|*AADSTS*) warn "Not logged in or the token expired: az login (add --tenant <id> if you have several).";;
  esac
}
# azo CMD...: run az, return stdout, on failure print the real error + a hint and abort.
azo() {
  local out
  if out="$(az "$@" 2>"$ERRF")"; then printf '%s' "$out"; return 0; fi
  local err; err="$(cat "$ERRF")"
  printf '\033[1;31mFAILED:\033[0m az %s\n%s\n' "$(sed -E 's/(key|secret|password|connection-string)[= ][^ ]*/\1=***/Ig' <<<"$*" | cut -c1-200)" "$err" >&2
  explain "$err"; exit 1
}
# azq CMD...: run az, never abort; return its status (used for existence checks and best-effort steps)
azq() { az "$@" >/dev/null 2>"$ERRF"; }
have() { command -v "$1" >/dev/null 2>&1; }

# ------------------------------------------------------------------ configuration
PREFIX="${PREFIX:-hcrag}"; LOCATION="${LOCATION:-eastus}"
RESOURCE_GROUP="${RESOURCE_GROUP:-rg-${PREFIX}}"
LAW_NAME="${LAW_NAME:-log-${PREFIX}}"; CAE_NAME="${CAE_NAME:-cae-${PREFIX}}"
APP_NAME="${APP_NAME:-${PREFIX}-api}"; REDIS_APP="${REDIS_APP:-${PREFIX}-redis}"; REDIS_NAME="${REDIS_NAME:-${PREFIX}-redis-$RANDOM}"
IDENTITY_NAME="${IDENTITY_NAME:-id-${PREFIX}}"; JOB_NAME="${JOB_NAME:-${PREFIX}-ingest}"
IMAGE_REPO="${IMAGE_REPO:-healthcare-graph-rag}"; IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)}"
CPU="${CPU:-2.0}"; MEMORY="${MEMORY:-4Gi}"            # 2 uvicorn workers x (bge-base ~0.45 GB + torch + index) ~ 3 GB: 4Gi leaves headroom
MIN_REPLICAS="${MIN_REPLICAS:-1}"; MAX_REPLICAS="${MAX_REPLICAS:-10}"; HTTP_CONCURRENCY="${HTTP_CONCURRENCY:-50}"; WEB_CONCURRENCY="${WEB_CONCURRENCY:-2}"
REDIS_MODE="${REDIS_MODE:-containerapp}"; REDIS_WAIT_MIN="${REDIS_WAIT_MIN:-25}"; INGEST_MODE="${INGEST_MODE:-job}"
COSMOS_DATABASE="${COSMOS_DATABASE:-healthcare_graph}"; KEYVAULT_NAME="${KEYVAULT_NAME:-}"
STEP="all"; [[ "${1:-}" == "--only" ]] && STEP="${2:?--only needs a step}"
want() { [[ "$STEP" == all || "$STEP" == "$1" ]]; }
STATE_FILE="${STATE_FILE:-infra/.deploy_state.env}"      # git-ignored; lets --only steps reuse earlier results
[[ -f "$STATE_FILE" ]] && source "$STATE_FILE"
save_state() { { for v in ACR_NAME ACR_LOGIN REDIS_URL_VALUE FQDN IMAGE; do [[ -n "${!v:-}" ]] && printf '%s=%q\n' "$v" "${!v}"; done; } >"$STATE_FILE"; chmod 600 "$STATE_FILE"; }

# ACR names are global, 5-50 alphanumerics: derive a stable suffix from the subscription id so re-runs find the same registry.
preflight() {
  log "Preflight"
  if [[ "$DRY_RUN" != 1 ]]; then
    have az || die "Azure CLI not found. Install: https://learn.microsoft.com/cli/azure/install-azure-cli"
    azq account show || die "Not logged in. Run: az login   (then: az account set --subscription <id>)"
  fi
  [[ -n "${SUBSCRIPTION_ID:-}" ]] && azo account set --subscription "$SUBSCRIPTION_ID" >/dev/null
  SUB="$(azo account show --query id -o tsv)"
  ACR_NAME="${ACR_NAME:-${PREFIX//[^a-z0-9]/}$(printf '%s' "$SUB" | tr -d '-' | cut -c1-8)}"
  azq extension show --name containerapp || { log "Installing az containerapp extension"; azo extension add --name containerapp --upgrade -y >/dev/null; }
  azo config set extension.use_dynamic_install=yes_without_prompt >/dev/null || true
  for ns in Microsoft.App Microsoft.OperationalInsights Microsoft.ContainerRegistry Microsoft.ManagedIdentity $([[ -n "$KEYVAULT_NAME" ]] && echo Microsoft.KeyVault) $([[ "$REDIS_MODE" == managed ]] && echo Microsoft.Cache); do
    state="$(az provider show -n "$ns" --query registrationState -o tsv 2>/dev/null || echo NotRegistered)"
    if [[ "$state" != Registered ]]; then log "Registering provider $ns (was: $state)"; azo provider register --namespace "$ns" --wait >/dev/null; fi
  done
  [[ "$MIN_REPLICAS" -ge 1 ]] || warn "MIN_REPLICAS<1 means cold starts of the bge model (~20-40 s)"
}

# ------------------------------------------------------------------ 1. infrastructure
ensure_infra() {
  log "Resource group $RESOURCE_GROUP ($LOCATION)"
  azo group create -n "$RESOURCE_GROUP" -l "$LOCATION" >/dev/null

  log "Container registry $ACR_NAME"
  azq acr show -n "$ACR_NAME" -g "$RESOURCE_GROUP" || azo acr create -n "$ACR_NAME" -g "$RESOURCE_GROUP" -l "$LOCATION" --sku Basic --admin-enabled false >/dev/null
  ACR_LOGIN="$(azo acr show -n "$ACR_NAME" -g "$RESOURCE_GROUP" --query loginServer -o tsv)"

  log "Managed identity $IDENTITY_NAME (pulls from ACR, reads Key Vault)"
  azq identity show -n "$IDENTITY_NAME" -g "$RESOURCE_GROUP" || azo identity create -n "$IDENTITY_NAME" -g "$RESOURCE_GROUP" -l "$LOCATION" >/dev/null
  ID_RES="$(azo identity show -n "$IDENTITY_NAME" -g "$RESOURCE_GROUP" --query id -o tsv)"
  ID_PRINCIPAL="$(azo identity show -n "$IDENTITY_NAME" -g "$RESOURCE_GROUP" --query principalId -o tsv)"
  ACR_ID="$(azo acr show -n "$ACR_NAME" -g "$RESOURCE_GROUP" --query id -o tsv)"
  assign_role "$ID_PRINCIPAL" AcrPull "$ACR_ID"

  log "Log Analytics $LAW_NAME + Container Apps environment $CAE_NAME"
  azq monitor log-analytics workspace show -g "$RESOURCE_GROUP" -n "$LAW_NAME" || azo monitor log-analytics workspace create -g "$RESOURCE_GROUP" -n "$LAW_NAME" -l "$LOCATION" >/dev/null
  LAW_ID="$(azo monitor log-analytics workspace show -g "$RESOURCE_GROUP" -n "$LAW_NAME" --query customerId -o tsv)"
  LAW_KEY="$(azo monitor log-analytics workspace get-shared-keys -g "$RESOURCE_GROUP" -n "$LAW_NAME" --query primarySharedKey -o tsv)"
  azq containerapp env show -n "$CAE_NAME" -g "$RESOURCE_GROUP" || azo containerapp env create -n "$CAE_NAME" -g "$RESOURCE_GROUP" -l "$LOCATION" \
      --logs-workspace-id "$LAW_ID" --logs-workspace-key "$LAW_KEY" >/dev/null

  if [[ -n "$KEYVAULT_NAME" ]]; then
    log "Key Vault $KEYVAULT_NAME (RBAC mode)"
    azq keyvault show -n "$KEYVAULT_NAME" -g "$RESOURCE_GROUP" || azo keyvault create -n "$KEYVAULT_NAME" -g "$RESOURCE_GROUP" -l "$LOCATION" --enable-rbac-authorization true >/dev/null
    KV_ID="$(azo keyvault show -n "$KEYVAULT_NAME" -g "$RESOURCE_GROUP" --query id -o tsv)"
    assign_role "$ID_PRINCIPAL" "Key Vault Secrets User" "$KV_ID"
    ME="$(az ad signed-in-user show --query id -o tsv 2>/dev/null || true)"   # so this script can write the secrets
    [[ -n "$ME" ]] && assign_role "$ME" "Key Vault Secrets Officer" "$KV_ID" User
  fi

  if [[ "${CREATE_APPINSIGHTS:-0}" == 1 ]]; then
    log "Application Insights ${PREFIX}-ai"
    azo extension add --name application-insights --upgrade -y >/dev/null 2>&1 || true
    azq monitor app-insights component show -a "${PREFIX}-ai" -g "$RESOURCE_GROUP" || azo monitor app-insights component create -a "${PREFIX}-ai" -g "$RESOURCE_GROUP" -l "$LOCATION" \
        --workspace "$(azo monitor log-analytics workspace show -g "$RESOURCE_GROUP" -n "$LAW_NAME" --query id -o tsv)" >/dev/null
    APPINSIGHTS_CS="$(azo monitor app-insights component show -a "${PREFIX}-ai" -g "$RESOURCE_GROUP" --query connectionString -o tsv)"
  fi
  ensure_redis
  save_state
}

assign_role() {   # principal role scope [principalType]  (idempotent; role assignments can take ~1 min to propagate)
  local p="$1" r="$2" s="$3" t="${4:-ServicePrincipal}"
  if [[ -n "$(az role assignment list --assignee "$p" --role "$r" --scope "$s" --query '[0].id' -o tsv 2>/dev/null || true)" ]]; then return 0; fi
  azo role assignment create --assignee-object-id "$p" --assignee-principal-type "$t" --role "$r" --scope "$s" >/dev/null
}

ensure_redis() {
  case "$REDIS_MODE" in
  existing) [[ -n "${REDIS_URL:-}" ]] || die "REDIS_MODE=existing needs REDIS_URL (rediss://:<key>@host:6380/0)"; REDIS_URL_VALUE="$REDIS_URL";;
  managed)
    log "Azure Cache for Redis $REDIS_NAME (Basic C0): provisioning takes 15-30 min; waiting up to ${REDIS_WAIT_MIN} min, then falling back to the Container App redis"
    if ! azq redis show -n "$REDIS_NAME" -g "$RESOURCE_GROUP"; then
      azo redis create -n "$REDIS_NAME" -g "$RESOURCE_GROUP" -l "$LOCATION" --sku Basic --vm-size c0 --minimum-tls-version 1.2 --no-wait >/dev/null
    fi
    local waited=0 st=""
    while (( waited < REDIS_WAIT_MIN * 60 )); do
      st="$(az redis show -n "$REDIS_NAME" -g "$RESOURCE_GROUP" --query provisioningState -o tsv 2>/dev/null || true)"
      [[ "$st" == Succeeded ]] && break; [[ "$DRY_RUN" == 1 ]] && break; sleep 30; waited=$((waited + 30))
    done
    if [[ "$st" == Succeeded || "$DRY_RUN" == 1 ]]; then
      local host key; host="$(azo redis show -n "$REDIS_NAME" -g "$RESOURCE_GROUP" --query hostName -o tsv)"
      key="$(azo redis list-keys -n "$REDIS_NAME" -g "$RESOURCE_GROUP" --query primaryKey -o tsv)"
      REDIS_URL_VALUE="rediss://:${key}@${host}:6380/0"
    else
      warn "managed Redis still '$st' after ${REDIS_WAIT_MIN} min; using the Container App redis for now (re-run with REDIS_MODE=managed later to switch)"
      ensure_redis_app
    fi;;
  containerapp|*) ensure_redis_app;;
  esac
}
ensure_redis_app() {   # one internal TCP app shared by every replica (a per-replica sidecar would give each replica its own, useless, cache)
  log "Redis as an internal Container App ($REDIS_APP)"
  if ! azq containerapp show -n "$REDIS_APP" -g "$RESOURCE_GROUP"; then
    azo containerapp create -n "$REDIS_APP" -g "$RESOURCE_GROUP" --environment "$CAE_NAME" --image docker.io/library/redis:7-alpine \
      --ingress internal --transport tcp --target-port 6379 --exposed-port 6379 --min-replicas 1 --max-replicas 1 --cpu 0.5 --memory 1Gi >/dev/null
  fi
  REDIS_URL_VALUE="redis://${REDIS_APP}:6379/0"   # reachable only inside the environment; no auth, no persistence (it is a cache)
}

# ------------------------------------------------------------------ 2. image
build_image() {
  IMAGE="${ACR_LOGIN}/${IMAGE_REPO}:${IMAGE_TAG}"
  log "Building $IMAGE in ACR (bge model + index baked in; first build is slow: ~10-15 min)"
  if az acr build -r "$ACR_NAME" -g "$RESOURCE_GROUP" -t "${IMAGE_REPO}:${IMAGE_TAG}" -f Dockerfile . 2>"$ERRF"; then :; else   # build log streams on stdout
    local err; err="$(cat "$ERRF")"; echo "$err" >&2; explain "$err"
    if have docker && [[ "$err" == *Tasks* || "$err" == *"not supported"* || "$err" == *Forbidden* ]]; then
      warn "falling back to local docker build + push"
      azo acr login -n "$ACR_NAME" >/dev/null; docker build -t "$IMAGE" . && docker push "$IMAGE"
    else die "image build failed (see above)"; fi
  fi
  save_state
}

# ------------------------------------------------------------------ 3. existing data services -> app settings
resolve_data() {
  log "Resolving existing Cosmos DB / Storage"
  if [[ -z "${COSMOS_ENDPOINT:-}" || -z "${COSMOS_KEY:-}" ]]; then
    [[ -n "${COSMOS_ACCOUNT:-}" && -n "${COSMOS_RG:-}" ]] || die "Set COSMOS_ACCOUNT + COSMOS_RG (or COSMOS_ENDPOINT + COSMOS_KEY) for the existing Cosmos DB account"
    COSMOS_ENDPOINT="$(azo cosmosdb show -n "$COSMOS_ACCOUNT" -g "$COSMOS_RG" --query documentEndpoint -o tsv)"
    COSMOS_KEY="$(azo cosmosdb keys list -n "$COSMOS_ACCOUNT" -g "$COSMOS_RG" --type keys --query primaryMasterKey -o tsv)"
  fi
  if [[ -z "${AZURE_STORAGE_CONNECTION_STRING:-}" ]]; then
    [[ -n "${STORAGE_ACCOUNT:-}" && -n "${STORAGE_RG:-}" ]] || die "Set STORAGE_ACCOUNT + STORAGE_RG (or AZURE_STORAGE_CONNECTION_STRING) for the existing Blob storage account"
    AZURE_STORAGE_CONNECTION_STRING="$(azo storage account show-connection-string -n "$STORAGE_ACCOUNT" -g "$STORAGE_RG" --query connectionString -o tsv)"
  fi
  export COSMOS_ENDPOINT COSMOS_KEY AZURE_STORAGE_CONNECTION_STRING
}

ensure_data_containers() {
  log "Cosmos database + containers (partition key /hospital_tenant_id)"
  if [[ -n "${COSMOS_ACCOUNT:-}" && -n "${COSMOS_RG:-}" ]]; then
    azq cosmosdb sql database show -a "$COSMOS_ACCOUNT" -g "$COSMOS_RG" -n "$COSMOS_DATABASE" || azo cosmosdb sql database create -a "$COSMOS_ACCOUNT" -g "$COSMOS_RG" -n "$COSMOS_DATABASE" >/dev/null
    # `embeddings` is created by the app's SDK (scripts.ingest) because only create-time can attach the DiskANN vector policy.
    for c in graph_nodes graph_edges chunks telemetry incidents; do
      azq cosmosdb sql container show -a "$COSMOS_ACCOUNT" -g "$COSMOS_RG" -d "$COSMOS_DATABASE" -n "$c" || \
        azo cosmosdb sql container create -a "$COSMOS_ACCOUNT" -g "$COSMOS_RG" -d "$COSMOS_DATABASE" -n "$c" --partition-key-path /hospital_tenant_id >/dev/null
      pk="$(az cosmosdb sql container show -a "$COSMOS_ACCOUNT" -g "$COSMOS_RG" -d "$COSMOS_DATABASE" -n "$c" --query 'resource.partitionKey.paths[0]' -o tsv 2>/dev/null || echo /hospital_tenant_id)"
      [[ "$pk" == /hospital_tenant_id ]] || die "Cosmos container '$c' exists with partition key '$pk', not /hospital_tenant_id. Containers cannot be re-keyed: delete it or use another COSMOS_DATABASE."
    done
    caps="$(az cosmosdb show -n "$COSMOS_ACCOUNT" -g "$COSMOS_RG" --query 'capabilities[].name' -o tsv 2>/dev/null || true)"
    if [[ "$caps" != *EnableNoSQLVectorSearch* ]]; then
      if [[ "${ENABLE_COSMOS_VECTOR:-0}" == 1 ]]; then
        log "Enabling EnableNoSQLVectorSearch on $COSMOS_ACCOUNT (keeping: ${caps//$'\n'/ })"
        # `--capabilities` REPLACES the list, so pass the existing ones too
        azo cosmosdb update -n "$COSMOS_ACCOUNT" -g "$COSMOS_RG" --capabilities $caps EnableNoSQLVectorSearch >/dev/null
      else
        warn "Cosmos account lacks EnableNoSQLVectorSearch: the app falls back to client-side vector search (fine at this size). To enable: ENABLE_COSMOS_VECTOR=1 (modifies the existing account; takes minutes)."
      fi
    fi
  else
    warn "COSMOS_ACCOUNT/COSMOS_RG not set: skipping container pre-creation; scripts.ingest creates them (partition key /hospital_tenant_id) on first write"
  fi
  # Blob containers are created on first use by AzureBlobStore (raw-docs, graph-snapshots); create them here too so permission problems show up now.
  for c in raw-docs graph-snapshots; do
    azq storage container create --name "$c" --connection-string "$AZURE_STORAGE_CONNECTION_STRING" || warn "could not create blob container $c: $(cat "$ERRF" | head -c 200)"
  done
}

# ------------------------------------------------------------------ 4. ingestion against BACKEND=azure
run_ingest() {
  case "$INGEST_MODE" in
  skip) warn "INGEST_MODE=skip: the app will refuse to start on an empty index"; return;;
  local)
    log "Ingesting from this machine with BACKEND=azure (needs: pip install -e . and the bge model)"
    BACKEND=azure EMBEDDING_MODE=bge COSMOS_DATABASE="$COSMOS_DATABASE" python -m scripts.ingest;;
  job|*)
    log "Ingesting with a one-off Container Apps job ($JOB_NAME) running the same image"
    local env=("BACKEND=azure" "EMBEDDING_MODE=bge" "COSMOS_DATABASE=$COSMOS_DATABASE" "COSMOS_ENDPOINT=$COSMOS_ENDPOINT" "COSMOS_KEY=secretref:cosmos-key" "AZURE_STORAGE_CONNECTION_STRING=secretref:storage-cs")
    local secrets=("cosmos-key=$COSMOS_KEY" "storage-cs=$AZURE_STORAGE_CONNECTION_STRING")
    local verb=create; azq containerapp job show -n "$JOB_NAME" -g "$RESOURCE_GROUP" && verb=update
    if [[ $verb == create ]]; then
      azo containerapp job create -n "$JOB_NAME" -g "$RESOURCE_GROUP" --environment "$CAE_NAME" --trigger-type Manual --replica-timeout 3600 --replica-retry-limit 1 \
        --replica-completion-count 1 --parallelism 1 --image "$IMAGE" --cpu 2.0 --memory 4Gi \
        --registry-server "$ACR_LOGIN" --registry-identity "$ID_RES" --mi-user-assigned "$ID_RES" \
        --command python --args scripts/ingest.py --secrets "${secrets[@]}" --env-vars "${env[@]}" >/dev/null
    else
      azo containerapp job secret set -n "$JOB_NAME" -g "$RESOURCE_GROUP" --secrets "${secrets[@]}" >/dev/null
      azo containerapp job update -n "$JOB_NAME" -g "$RESOURCE_GROUP" --image "$IMAGE" --set-env-vars "${env[@]}" >/dev/null
    fi
    local exec_name; exec_name="$(azo containerapp job start -n "$JOB_NAME" -g "$RESOURCE_GROUP" --query name -o tsv)"
    log "Job execution $exec_name started; waiting (up to 30 min)"
    local t=0 st=""
    while (( t < 1800 )); do
      st="$(az containerapp job execution show -n "$JOB_NAME" -g "$RESOURCE_GROUP" --job-execution-name "$exec_name" --query properties.status -o tsv 2>/dev/null || true)"
      case "$st" in Succeeded) log "ingest job succeeded"; return;; Failed|Degraded) die "ingest job $st. Logs: az containerapp job logs show -n $JOB_NAME -g $RESOURCE_GROUP --container $JOB_NAME --execution $exec_name --follow";; esac
      [[ "$DRY_RUN" == 1 ]] && return; sleep 20; t=$((t + 20))
    done
    die "ingest job did not finish in 30 min (status: ${st:-unknown})";;
  esac
}

# ------------------------------------------------------------------ 5. the app
secret_arg() {   # name value : inline secret, or Key Vault reference when KEYVAULT_NAME is set
  local name="$1" value="$2"
  if [[ -n "$KEYVAULT_NAME" ]]; then
    azo keyvault secret set --vault-name "$KEYVAULT_NAME" --name "$name" --value "$value" >/dev/null
    printf '%s=keyvaultref:https://%s.vault.azure.net/secrets/%s,identityref:%s' "$name" "$KEYVAULT_NAME" "$name" "$ID_RES"
  else printf '%s=%s' "$name" "$value"; fi
}

deploy_app() {
  log "Deploying Container App $APP_NAME"
  local exists=0; azq containerapp show -n "$APP_NAME" -g "$RESOURCE_GROUP" && exists=1
  local secrets=() env=("BACKEND=azure" "EMBEDDING_MODE=bge" "WEB_CONCURRENCY=$WEB_CONCURRENCY" "COSMOS_DATABASE=$COSMOS_DATABASE" "COSMOS_ENDPOINT=$COSMOS_ENDPOINT"
        "COSMOS_KEY=secretref:cosmos-key" "AZURE_STORAGE_CONNECTION_STRING=secretref:storage-cs" "REDIS_URL=secretref:redis-url" "LOG_LEVEL=INFO")
  secrets+=("$(secret_arg cosmos-key "$COSMOS_KEY")" "$(secret_arg storage-cs "$AZURE_STORAGE_CONNECTION_STRING")" "$(secret_arg redis-url "$REDIS_URL_VALUE")")
  if [[ -n "${API_KEYS:-}" ]]; then secrets+=("$(secret_arg api-keys "$API_KEYS")"); env+=("API_KEYS=secretref:api-keys")
  elif (( exists )); then env+=("API_KEYS=secretref:api-keys"); log "API_KEYS unset: keeping the existing api-keys secret"
  else die "API_KEYS is required for the first deploy, e.g. export API_KEYS='ops=\$(openssl rand -hex 16):admin:*'"; fi
  if [[ -n "${OPENAI_API_KEY:-}" ]]; then secrets+=("$(secret_arg openai-key "$OPENAI_API_KEY")"); env+=("OPENAI_API_KEY=secretref:openai-key" "LLM_MODE=live")
  elif [[ -n "${AZURE_OPENAI_API_KEY:-}" && -n "${AZURE_OPENAI_ENDPOINT:-}" ]]; then
    secrets+=("$(secret_arg aoai-key "$AZURE_OPENAI_API_KEY")"); env+=("AZURE_OPENAI_API_KEY=secretref:aoai-key" "AZURE_OPENAI_ENDPOINT=$AZURE_OPENAI_ENDPOINT" "LLM_MODE=live")
  else env+=("LLM_MODE=mock"); warn "no LLM key set: deploying with LLM_MODE=mock (offline stand-in model)"; fi
  [[ -n "${APPINSIGHTS_CS:-}" ]] && { secrets+=("$(secret_arg appinsights-cs "$APPINSIGHTS_CS")"); env+=("APPLICATIONINSIGHTS_CONNECTION_STRING=secretref:appinsights-cs"); }
  [[ "${CHAOS_ENABLED:-false}" == true ]] && env+=("CHAOS_ENABLED=true")
  [[ -n "${RATE_LIMIT_PER_MIN:-}" ]] && env+=("RATE_LIMIT_PER_MIN=$RATE_LIMIT_PER_MIN")   # per key, per replica; the 120 default throttles load tests (429s)

  if (( exists )); then
    azo containerapp secret set -n "$APP_NAME" -g "$RESOURCE_GROUP" --secrets "${secrets[@]}" >/dev/null
    azo containerapp update -n "$APP_NAME" -g "$RESOURCE_GROUP" --image "$IMAGE" --cpu "$CPU" --memory "$MEMORY" --min-replicas "$MIN_REPLICAS" --max-replicas "$MAX_REPLICAS" \
      --set-env-vars "${env[@]}" --scale-rule-name http-concurrency --scale-rule-type http --scale-rule-http-concurrency "$HTTP_CONCURRENCY" >/dev/null
  else
    azo containerapp create -n "$APP_NAME" -g "$RESOURCE_GROUP" --environment "$CAE_NAME" --image "$IMAGE" \
      --registry-server "$ACR_LOGIN" --registry-identity "$ID_RES" --user-assigned "$ID_RES" \
      --ingress external --target-port 8000 --transport auto --cpu "$CPU" --memory "$MEMORY" --min-replicas "$MIN_REPLICAS" --max-replicas "$MAX_REPLICAS" \
      --scale-rule-name http-concurrency --scale-rule-type http --scale-rule-http-concurrency "$HTTP_CONCURRENCY" \
      --secrets "${secrets[@]}" --env-vars "${env[@]}" >/dev/null
  fi
  FQDN="$(azo containerapp show -n "$APP_NAME" -g "$RESOURCE_GROUP" --query properties.configuration.ingress.fqdn -o tsv)"
  # CORS must name the real origin, which only exists now
  azo containerapp update -n "$APP_NAME" -g "$RESOURCE_GROUP" --set-env-vars "CORS_ORIGINS=https://${FQDN}" >/dev/null
  save_state
  log "Revision status: $(az containerapp revision list -n "$APP_NAME" -g "$RESOURCE_GROUP" --query '[0].properties.{health:healthState,running:runningState}' -o tsv 2>/dev/null | tr '\t' ' ')"
  printf '\n  App FQDN:  https://%s\n  UI:        https://%s/\n  API docs:  https://%s/docs\n\n' "$FQDN" "$FQDN" "$FQDN"
}

# ------------------------------------------------------------------ 6. smoke test + docs
run_smoke() {
  [[ -n "${FQDN:-}" ]] || FQDN="$(azo containerapp show -n "$APP_NAME" -g "$RESOURCE_GROUP" --query properties.configuration.ingress.fqdn -o tsv)"
  [[ -n "${SMOKE_API_KEY:-}" ]] || SMOKE_API_KEY="$(printf '%s' "${API_KEYS:-}" | tr ',' '\n' | grep ':admin:' | head -1 | sed -E 's/^[^=]*=([^:]*):.*/\1/')"
  [[ -n "$SMOKE_API_KEY" ]] || die "set SMOKE_API_KEY (an admin key) to run the smoke test"
  log "Smoke test https://$FQDN"
  [[ "$DRY_RUN" == 1 ]] && { echo "    [dry-run] python scripts/smoke_test.py --url https://$FQDN" >&2; return; }
  python scripts/smoke_test.py --url "https://${FQDN}" --key "$SMOKE_API_KEY" --wait 300
}
write_docs() {
  [[ "$DRY_RUN" == 1 ]] && { echo "    [dry-run] would write URLs into docs/DEPLOYMENT.md" >&2; return; }
  [[ -n "${FQDN:-}" ]] || { warn "no FQDN known yet; skipping docs"; return; }
  local f=docs/DEPLOYMENT.md block; [[ -f "$f" ]] || die "$f missing"
  block="$(cat <<MD
- **Deployed:** $(date -u +%Y-%m-%dT%H:%MZ) from commit \`$(git rev-parse --short HEAD 2>/dev/null || echo n/a)\`, image \`${IMAGE:-n/a}\`
- **App / UI:** https://${FQDN}/
- **Health:** https://${FQDN}/health
- **API docs (Swagger):** https://${FQDN}/docs
- **Resource group:** \`${RESOURCE_GROUP}\` (${LOCATION}), registry \`${ACR_NAME}\`, environment \`${CAE_NAME}\`, app \`${APP_NAME}\`
MD
)"
  awk -v blk="$block" '/<!-- DEPLOYED:START -->/{print; print blk; skip=1; next} /<!-- DEPLOYED:END -->/{skip=0} !skip' "$f" >"$f.tmp" && mv "$f.tmp" "$f"
  log "Updated $f"
}

# ------------------------------------------------------------------ main
preflight
want infra && ensure_infra
if [[ "$STEP" != all && "$STEP" != infra ]]; then   # --only <later step>: recompute names that earlier steps derived
  ACR_LOGIN="${ACR_LOGIN:-$(azo acr show -n "$ACR_NAME" -g "$RESOURCE_GROUP" --query loginServer -o tsv)}"
  ID_RES="$(azo identity show -n "$IDENTITY_NAME" -g "$RESOURCE_GROUP" --query id -o tsv)"
  [[ -n "${REDIS_URL_VALUE:-}" ]] || REDIS_URL_VALUE="redis://${REDIS_APP}:6379/0"
fi
want image && build_image
IMAGE="${IMAGE:-${ACR_LOGIN:-}/${IMAGE_REPO}:${IMAGE_TAG}}"
if want data || want app; then resolve_data; fi
want data && { ensure_data_containers; run_ingest; }
want app && deploy_app
want smoke && run_smoke
want docs && write_docs
[[ -n "${FQDN:-}" ]] && printf 'FQDN=%s\n' "$FQDN"
exit 0
