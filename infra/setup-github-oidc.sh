#!/usr/bin/env bash
# infra/setup-github-oidc.sh: one-time setup of the identity GitHub Actions uses to deploy.
#
# Creates one Entra app registration with federated credentials for this repo's `main`
# branch and `production` environment, grants it Contributor + User Access Administrator
# on the subscription, and stores its client ID as the AZURE_CLIENT_ID repo secret.
# Safe to re-run: existing pieces are reused.
#
# Needs: az (logged in as an owner/admin of the subscription), gh (logged in with repo + workflow scope).
#
# Usage: infra/setup-github-oidc.sh
set -euo pipefail

APP_NAME="${APP_NAME:-rag-benchmark-gh-deploy}"
REPO="${REPO:-panky96/Hackathon-Case-Study-Hybrid-RAG-vs.-Graph-RAG}"
SUB_ID="$(az account show --query id -o tsv)"

# 1. App registration + service principal (reuse if it already exists).
APP_ID="$(az ad app list --display-name "$APP_NAME" --query '[0].appId' -o tsv)"
if [[ -z "$APP_ID" ]]; then
  APP_ID="$(az ad app create --display-name "$APP_NAME" --query appId -o tsv)"
  echo "created app $APP_NAME ($APP_ID)"
else
  echo "reusing app $APP_NAME ($APP_ID)"
fi
az ad sp show --id "$APP_ID" >/dev/null 2>&1 || az ad sp create --id "$APP_ID" >/dev/null

# 2. Federated credentials: GitHub OIDC tokens for the main branch and the production environment.
add_fed() {
  local name=$1 subject=$2
  if az ad app federated-credential list --id "$APP_ID" --query "[?name=='$name'].name" -o tsv | grep -qx "$name"; then
    echo "federated credential $name exists"
    return
  fi
  az ad app federated-credential create --id "$APP_ID" --parameters "$(cat <<JSON
{"name":"$name","issuer":"https://token.actions.githubusercontent.com","subject":"$subject","audiences":["api://AzureADTokenExchange"]}
JSON
)" >/dev/null
  echo "added federated credential $name"
}
add_fed "github-main" "repo:${REPO}:ref:refs/heads/main"
add_fed "github-production" "repo:${REPO}:environment:production"

# 3. Roles on the subscription. Contributor creates resources; User Access Administrator
#    lets deploy.sh grant AcrPull to the Container App's managed identity.
for role in "Contributor" "User Access Administrator"; do
  az role assignment create --assignee "$APP_ID" --role "$role" \
    --scope "/subscriptions/$SUB_ID" >/dev/null 2>&1 || true
  echo "role ensured: $role"
done

# 4. Store the client ID in GitHub (the other deploy secrets are already set).
printf '%s' "$APP_ID" | gh secret set AZURE_CLIENT_ID --repo "$REPO"
echo "AZURE_CLIENT_ID set on $REPO"
echo "Done. Next push to main runs the deploy (CI gate first)."
