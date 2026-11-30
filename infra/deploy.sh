#!/usr/bin/env bash
# infra/deploy.sh: idempotent Azure provisioning for the RAG benchmark.
#
# For every resource: EXISTS -> leave it alone; missing -> CREATE it.
# Existing Container App: secrets are re-applied from GitHub/.env on every run
# (so key rotation takes effect); config variables are only ADDED when missing and
# never overwritten, so portal edits to non-secret values persist.
#
# Usage:
#   infra/deploy.sh                  check and create what is missing
#   infra/deploy.sh --dry-run        report only, change nothing
#   infra/deploy.sh --only <step>    run one step: group|storage|cosmos|redis|monitor|acr|aca
#   infra/deploy.sh --teardown       delete the resource group (asks for the name to confirm)
#
# Defaults live in this file and in config.py. Override any of them by exporting
# the variable, or (for config.py variables) by setting it in .env.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

DRY_RUN=0
ONLY=""
TEARDOWN=0

usage() { sed -n '2,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
die() { echo "ERROR: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --only) ONLY="${2:-}"; shift ;;
    --teardown) TEARDOWN=1 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown argument: $1 (see --help)" ;;
  esac
  shift
done

# ---- Azure target (defaults; override via env) ------------------------------
: "${AZURE_SUBSCRIPTION_NAME:=PRODUCTION_Central_1777433995267}"
: "${RESOURCE_GROUP:=rg-rag-benchmark}"
: "${LOCATION:=eastus}"
: "${LOG_WORKSPACE:=log-ragbench}"
: "${APP_INSIGHTS:=appi-ragbench}"
: "${ACA_ENV:=cae-ragbench}"
: "${ACA_APP:=ca-ragbench-api}"
: "${TARGET_PORT:=8080}"               # bootstrap image listens on 80; app image runs non-root on 8080
: "${ACA_MIN_REPLICAS:=2}"
: "${ACA_MAX_REPLICAS:=50}"
: "${ACA_HTTP_CONCURRENCY:=100}"
: "${BOOTSTRAP_IMAGE:=mcr.microsoft.com/azuredocs/containerapps-helloworld:latest}"
: "${ACR_SKU:=Basic}"
: "${REDIS_SKU:=Basic}"
: "${REDIS_VM_SIZE:=c0}"
: "${COSMOS_MAX_RU:=4000}"             # autoscale ceiling for the chunks container (vector index)
: "${COSMOS_MAX_RU_AUX:=1000}"         # autoscale ceiling for graph and traces containers

# ---- Helpers ----------------------------------------------------------------
say()  { printf '  %-14s %s\n' "[$1]" "$2"; }
want() { [[ -z "$ONLY" || "$ONLY" == "$1" ]]; }
exists() { "$@" >/dev/null 2>&1; }

# create LABEL NAME -- COMMAND...   (prints only, in dry-run)
create() {
  local label=$1 name=$2
  shift 2
  if (( DRY_RUN )); then
    say "WOULD CREATE" "$label $name"
    return 0
  fi
  say "CREATING" "$label $name"
  if "$@" >/dev/null; then
    say "CREATED" "$label $name"
  else
    say "FAILED" "$label $name"
    return 1
  fi
}

# Poll a query until it returns "Succeeded" (Redis takes 15-20 min).
wait_succeeded() {
  local label=$1
  shift
  local tries=0
  until [[ "$("$@" 2>/dev/null)" == "Succeeded" ]]; do
    if (( ++tries > 120 )); then
      say "FAILED" "$label did not reach Succeeded within 30 min"
      return 1
    fi
    sleep 15
  done
  say "READY" "$label"
}

# ---- Prerequisites ----------------------------------------------------------
command -v az >/dev/null || die "Azure CLI (az) is not installed"
command -v python3 >/dev/null || die "python3 is required (reads config.py)"
az account show >/dev/null 2>&1 || die "Not logged in. Run: az login"
if ! az account set --subscription "$AZURE_SUBSCRIPTION_NAME" 2>/dev/null; then
  die "subscription '$AZURE_SUBSCRIPTION_NAME' not found or not accessible"
fi
SUB_ID=$(az account show --query id -o tsv)
echo "Subscription: $AZURE_SUBSCRIPTION_NAME ($SUB_ID)"
echo "Mode: $([[ $DRY_RUN -eq 1 ]] && echo DRY-RUN || echo LIVE)$([[ $TEARDOWN -eq 1 ]] && echo ' TEARDOWN' || true)"

# Derived names: stable per subscription, so reruns find the same resources.
SUFFIX=$(printf '%s' "$SUB_ID" | md5sum | cut -c1-6)
: "${STORAGE_ACCOUNT:=stragbench$SUFFIX}"
: "${COSMOS_ACCOUNT:=cosmos-ragbench-$SUFFIX}"
: "${REDIS_NAME:=redis-ragbench-$SUFFIX}"
: "${ACR_NAME:=acragbench$SUFFIX}"

# ---- Teardown ---------------------------------------------------------------
if (( TEARDOWN )); then
  if (( DRY_RUN )); then
    say "WOULD DELETE" "resource group $RESOURCE_GROUP and everything in it"
    exit 0
  fi
  read -r -p "Type the resource group name to delete it ($RESOURCE_GROUP): " answer
  [[ "$answer" == "$RESOURCE_GROUP" ]] || die "confirmation did not match; nothing deleted"
  az group delete -n "$RESOURCE_GROUP" --yes --no-wait
  say "DELETING" "resource group $RESOURCE_GROUP (async)"
  exit 0
fi

# ---- Load config defaults + .env (process env wins) -------------------------
# config.py resolves every app variable (default < .env < process env) and prints
# shell exports. Values are evaluated in this shell only; nothing is echoed.
EXPORTS=$(python3 "$ROOT/config.py" --export-env)
eval "$EXPORTS"
SCHEMA_LIST=$(python3 "$ROOT/config.py" --list)

if [[ -n "$ONLY" ]] && [[ ! " group storage cosmos redis monitor acr aca " == *" $ONLY "* ]]; then
  die "--only must be one of: group storage cosmos redis monitor acr aca"
fi

# ---- 1. Resource group ------------------------------------------------------
if want group; then
  echo "== Resource group"
  if exists az group show -n "$RESOURCE_GROUP"; then
    say "EXISTS" "$RESOURCE_GROUP"
  else
    create group "$RESOURCE_GROUP" az group create -n "$RESOURCE_GROUP" -l "$LOCATION"
  fi
fi

# ---- 2. Storage account + blob containers -----------------------------------
if want storage; then
  echo "== Storage"
  if exists az storage account show -n "$STORAGE_ACCOUNT" -g "$RESOURCE_GROUP"; then
    say "EXISTS" "storage $STORAGE_ACCOUNT"
  else
    create storage "$STORAGE_ACCOUNT" az storage account create \
      -n "$STORAGE_ACCOUNT" -g "$RESOURCE_GROUP" -l "$LOCATION" \
      --sku Standard_LRS --kind StorageV2 --min-tls-version TLS1_2 \
      --allow-blob-public-access false
  fi
  # Container checks need a live account; skip them (they would retry for minutes) if it is missing.
  account_ready=0
  exists az storage account show -n "$STORAGE_ACCOUNT" -g "$RESOURCE_GROUP" && account_ready=1
  for container in "$BLOB_CONTAINER_RAW" "$BLOB_CONTAINER_CHUNKS" "$BLOB_CONTAINER_GRAPH"; do
    found=""
    if (( account_ready )); then
      found=$(az storage container exists -n "$container" --account-name "$STORAGE_ACCOUNT" \
        --auth-mode key --query exists -o tsv 2>/dev/null || true)
    fi
    if [[ "$found" == "true" ]]; then
      say "EXISTS" "container $container"
    else
      create container "$container" az storage container create \
        -n "$container" --account-name "$STORAGE_ACCOUNT" --auth-mode key
    fi
  done
fi

# ---- 3. Cosmos DB (NoSQL, vector search) ------------------------------------
if want cosmos; then
  echo "== Cosmos DB"
  if exists az cosmosdb show -n "$COSMOS_ACCOUNT" -g "$RESOURCE_GROUP"; then
    say "EXISTS" "cosmos account $COSMOS_ACCOUNT"
  else
    create cosmos "$COSMOS_ACCOUNT" az cosmosdb create \
      -n "$COSMOS_ACCOUNT" -g "$RESOURCE_GROUP" \
      --locations regionName="$LOCATION" failoverPriority=0 \
      --capabilities EnableNoSQLVectorSearch \
      --default-consistency-level Session
  fi

  if exists az cosmosdb sql database show -a "$COSMOS_ACCOUNT" -g "$RESOURCE_GROUP" -n "$COSMOS_DATABASE"; then
    say "EXISTS" "database $COSMOS_DATABASE"
  else
    # No database-level throughput: vector indexing needs dedicated container throughput.
    create database "$COSMOS_DATABASE" az cosmosdb sql database create \
      -a "$COSMOS_ACCOUNT" -g "$RESOURCE_GROUP" -n "$COSMOS_DATABASE"
  fi

  cosmos_container() { # NAME [extra az args...]
    local name=$1
    shift
    if exists az cosmosdb sql container show -a "$COSMOS_ACCOUNT" -g "$RESOURCE_GROUP" \
         -d "$COSMOS_DATABASE" -n "$name"; then
      say "EXISTS" "container $name"
    else
      create container "$name" az cosmosdb sql container create \
        -a "$COSMOS_ACCOUNT" -g "$RESOURCE_GROUP" -d "$COSMOS_DATABASE" -n "$name" \
        -p "$COSMOS_PARTITION_KEY" "$@"
    fi
  }
  cosmos_container "$COSMOS_CONTAINER_CHUNKS" \
    --vector-embeddings "@$ROOT/infra/cosmos/vector-embedding-policy.json" \
    --idx "@$ROOT/infra/cosmos/indexing-policy.json" --max-throughput "$COSMOS_MAX_RU"
  cosmos_container "$COSMOS_CONTAINER_GRAPH" --max-throughput "$COSMOS_MAX_RU_AUX"
  cosmos_container "$COSMOS_CONTAINER_TRACES" --max-throughput "$COSMOS_MAX_RU_AUX"
fi

# ---- 4. Redis ---------------------------------------------------------------
if want redis; then
  echo "== Redis"
  if exists az redis show -n "$REDIS_NAME" -g "$RESOURCE_GROUP"; then
    say "EXISTS" "redis $REDIS_NAME"
  else
    create redis "$REDIS_NAME" az redis create \
      -n "$REDIS_NAME" -g "$RESOURCE_GROUP" -l "$LOCATION" \
      --sku "$REDIS_SKU" --vm-size "$REDIS_VM_SIZE" --minimum-tls-version 1.2
  fi
  if (( ! DRY_RUN )); then
    wait_succeeded "redis $REDIS_NAME" az redis show -n "$REDIS_NAME" -g "$RESOURCE_GROUP" \
      --query provisioningState -o tsv
  fi
fi

# ---- 5. Log Analytics + Application Insights --------------------------------
if want monitor; then
  echo "== Monitoring"
  if exists az monitor log-analytics workspace show -n "$LOG_WORKSPACE" -g "$RESOURCE_GROUP"; then
    say "EXISTS" "log analytics $LOG_WORKSPACE"
  else
    create log-analytics "$LOG_WORKSPACE" az monitor log-analytics workspace create \
      -n "$LOG_WORKSPACE" -g "$RESOURCE_GROUP" -l "$LOCATION"
  fi
  if exists az monitor app-insights component show --app "$APP_INSIGHTS" -g "$RESOURCE_GROUP"; then
    say "EXISTS" "app insights $APP_INSIGHTS"
  else
    LAW_ID=$(az monitor log-analytics workspace show -n "$LOG_WORKSPACE" -g "$RESOURCE_GROUP" \
      --query id -o tsv 2>/dev/null || true)
    create app-insights "$APP_INSIGHTS" az monitor app-insights component create \
      --app "$APP_INSIGHTS" -g "$RESOURCE_GROUP" -l "$LOCATION" \
      --kind web --application-type web --workspace "${LAW_ID:-<log-analytics-id>}"
  fi
fi

# ---- 6. Container Registry --------------------------------------------------
if want acr; then
  echo "== Container Registry"
  if exists az acr show -n "$ACR_NAME" -g "$RESOURCE_GROUP"; then
    say "EXISTS" "acr $ACR_NAME"
  else
    create acr "$ACR_NAME" az acr create \
      -n "$ACR_NAME" -g "$RESOURCE_GROUP" -l "$LOCATION" --sku "$ACR_SKU"
  fi
  if (( ! DRY_RUN )); then
    az acr update -n "$ACR_NAME" -g "$RESOURCE_GROUP" --admin-enabled true >/dev/null
  fi
fi

# ---- 7. Container Apps environment + app ------------------------------------
if want aca; then
  echo "== Container Apps"
  if (( ! DRY_RUN )); then
    az extension add --name containerapp --upgrade --yes --only-show-errors >/dev/null
    for ns in Microsoft.App Microsoft.OperationalInsights; do
      state=$(az provider show -n "$ns" --query registrationState -o tsv)
      if [[ "$state" != "Registered" ]]; then
        az provider register -n "$ns" --wait >/dev/null
        say "REGISTERED" "$ns"
      fi
    done
  fi

  if exists az containerapp env show -n "$ACA_ENV" -g "$RESOURCE_GROUP"; then
    say "EXISTS" "container apps env $ACA_ENV"
  else
    LAW_CUSTOMER_ID=$(az monitor log-analytics workspace show -n "$LOG_WORKSPACE" -g "$RESOURCE_GROUP" \
      --query customerId -o tsv 2>/dev/null || true)
    LAW_KEY=$(az monitor log-analytics workspace get-shared-keys -n "$LOG_WORKSPACE" -g "$RESOURCE_GROUP" \
      --query primarySharedKey -o tsv 2>/dev/null || true)
    create aca-env "$ACA_ENV" az containerapp env create \
      -n "$ACA_ENV" -g "$RESOURCE_GROUP" -l "$LOCATION" \
      --logs-workspace-id "${LAW_CUSTOMER_ID:-<customer-id>}" \
      --logs-workspace-key "${LAW_KEY:-<key>}"
  fi

  # Fill Azure-derived secrets from the live resources, only where not set in .env / env.
  if (( ! DRY_RUN )); then
    if [[ -z "${AZURE_STORAGE_CONNECTION_STRING:-}" ]]; then
      AZURE_STORAGE_CONNECTION_STRING=$(az storage account show-connection-string \
        -n "$STORAGE_ACCOUNT" -g "$RESOURCE_GROUP" --query connectionString -o tsv)
      export AZURE_STORAGE_CONNECTION_STRING
    fi
    if [[ -z "${COSMOS_ENDPOINT:-}" ]]; then
      COSMOS_ENDPOINT=$(az cosmosdb show -n "$COSMOS_ACCOUNT" -g "$RESOURCE_GROUP" \
        --query documentEndpoint -o tsv)
      export COSMOS_ENDPOINT
    fi
    if [[ -z "${COSMOS_KEY:-}" ]]; then
      COSMOS_KEY=$(az cosmosdb keys list -n "$COSMOS_ACCOUNT" -g "$RESOURCE_GROUP" \
        --query primaryMasterKey -o tsv)
      export COSMOS_KEY
    fi
    if [[ -z "${REDIS_URL:-}" ]]; then
      REDIS_HOST=$(az redis show -n "$REDIS_NAME" -g "$RESOURCE_GROUP" --query hostName -o tsv)
      REDIS_PORT=$(az redis show -n "$REDIS_NAME" -g "$RESOURCE_GROUP" --query sslPort -o tsv)
      REDIS_PASS=$(az redis list-keys -n "$REDIS_NAME" -g "$RESOURCE_GROUP" --query primaryKey -o tsv)
      REDIS_URL="rediss://:${REDIS_PASS}@${REDIS_HOST}:${REDIS_PORT}/0"
      export REDIS_URL
    fi
    if [[ -z "${APPLICATIONINSIGHTS_CONNECTION_STRING:-}" ]]; then
      APPLICATIONINSIGHTS_CONNECTION_STRING=$(az monitor app-insights component show \
        --app "$APP_INSIGHTS" -g "$RESOURCE_GROUP" --query connectionString -o tsv)
      export APPLICATIONINSIGHTS_CONNECTION_STRING
    fi
  fi

  # Build env + secret args from config.py. Empty secrets are skipped.
  ENV_ARGS=()
  SECRET_ARGS=()
  while IFS=$'\t' read -r name kind; do
    value="${!name:-}"
    if [[ "$kind" == "secret" ]]; then
      [[ -z "$value" ]] && continue
      slug=$(tr '[:upper:]_' '[:lower:]-' <<<"$name")
      SECRET_ARGS+=("$slug=$value")
      ENV_ARGS+=("$name=secretref:$slug")
    else
      ENV_ARGS+=("$name=$value")
    fi
  done <<<"$SCHEMA_LIST"

  # Existing app: secrets are re-applied from GitHub/.env (so rotations take effect);
  # config variables are only ADDED when missing, never overwritten (portal edits persist).
  sync_app_config() {
    if (( DRY_RUN )); then
      say "WOULD SYNC" "secrets from GitHub/.env; add config vars missing on $ACA_APP"
      return 0
    fi
    local current add=() secret_sync=() name kind value slug
    current=$(az containerapp show -n "$ACA_APP" -g "$RESOURCE_GROUP" \
      --query "properties.template.containers[0].env[].name" -o tsv 2>/dev/null || true)
    while IFS=$'\t' read -r name kind; do
      value="${!name:-}"
      if [[ "$kind" == "secret" ]]; then
        [[ -z "$value" ]] && continue
        slug=$(tr '[:upper:]_' '[:lower:]-' <<<"$name")
        secret_sync+=("$slug=$value")
        grep -qxF "$name" <<<"$current" || add+=("$name=secretref:$slug")
      else
        grep -qxF "$name" <<<"$current" || add+=("$name=$value")
      fi
    done <<<"$SCHEMA_LIST"
    if (( ${#secret_sync[@]} > 0 )); then
      az containerapp secret set -n "$ACA_APP" -g "$RESOURCE_GROUP" \
        --secrets "${secret_sync[@]}" >/dev/null
      say "SYNCED" "${#secret_sync[@]} secret(s) on $ACA_APP"
    fi
    if (( ${#add[@]} > 0 )); then
      az containerapp update -n "$ACA_APP" -g "$RESOURCE_GROUP" \
        --set-env-vars "${add[@]}" >/dev/null
      say "ADDED" "${#add[@]} missing env var(s) on $ACA_APP"
    fi
    (( ${#add[@]} + ${#secret_sync[@]} > 0 )) || say "IN SYNC" "$ACA_APP"
  }

  if exists az containerapp show -n "$ACA_APP" -g "$RESOURCE_GROUP"; then
    say "EXISTS" "container app $ACA_APP"
    sync_app_config
  else
    ACR_LOGIN="$ACR_NAME.azurecr.io"
    ACR_USER="" ACR_PASS=""
    if (( ! DRY_RUN )); then
      ACR_USER=$(az acr credential show -n "$ACR_NAME" --query username -o tsv)
      ACR_PASS=$(az acr credential show -n "$ACR_NAME" --query 'passwords[0].value' -o tsv)
    fi
    SECRET_OPTS=()
    if (( ${#SECRET_ARGS[@]} > 0 )); then
      SECRET_OPTS=(--secrets "${SECRET_ARGS[@]}")
    fi
    create container-app "$ACA_APP" az containerapp create \
      -n "$ACA_APP" -g "$RESOURCE_GROUP" --environment "$ACA_ENV" \
      --image "$BOOTSTRAP_IMAGE" --target-port "$TARGET_PORT" --ingress external \
      --min-replicas "$ACA_MIN_REPLICAS" --max-replicas "$ACA_MAX_REPLICAS" \
      --scale-rule-name http-concurrency --scale-rule-type http \
      --scale-rule-http-concurrency "$ACA_HTTP_CONCURRENCY" \
      --registry-server "$ACR_LOGIN" --registry-username "$ACR_USER" --registry-password "$ACR_PASS" \
      --env-vars "${ENV_ARGS[@]}" "${SECRET_OPTS[@]}"

    if (( ! DRY_RUN )); then
      FQDN=$(az containerapp show -n "$ACA_APP" -g "$RESOURCE_GROUP" \
        --query properties.configuration.ingress.fqdn -o tsv)
      say "URL" "https://$FQDN"
    fi
  fi
fi

echo
echo "Done. $([[ $DRY_RUN -eq 1 ]] && echo 'Dry run: nothing was changed.' || echo 'Re-run any time; existing resources are left alone.')"
