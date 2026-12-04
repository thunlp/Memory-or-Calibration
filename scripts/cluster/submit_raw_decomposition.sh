#!/bin/bash
: "${MOC_ROOT:=$HOME/moc_workspace}"; export MOC_ROOT  # see docs/env.md
# One H100. Raw-text decomposition plus same-repo donors. Writes only under the new output dir.
set -euo pipefail

ROOT=${MOC_ROOT}/omni-agent-memory
OUT=${ROOT}/outputs/raw_decomposition
LOG=${OUT}/run.log
PROJECT="${PROJECT:?set PROJECT to your scheduler project}"
CLUSTER="${CLUSTER:?set CLUSTER to your scheduler cluster}"
RESOURCE_POOL="${RESOURCE_POOL:?set RESOURCE_POOL to your pool}"
IMAGE="${IMAGE:?set IMAGE to a CUDA/PyTorch container image}"
BILLING="${BILLING:?set BILLING to your cluster billing account}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export CCTL_NO_UPDATE_CHECK=1
export CCTL_SERVER="${CCTL_SERVER:?set CCTL_SERVER to your scheduler endpoint}"

mkdir -p "$OUT"
ENTRY="cd ${ROOT}/phase1_text_unit && { ${ROOT}/venvs/g0-tf4463/bin/python -u audit_raw_decomposition.py run-all; } > ${LOG} 2>&1; rc=\$?; echo \"--- summary (exit \${rc}) ---\"; tail -40 ${LOG}; sleep 180; exit \${rc}"

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "$ENTRY"
  exit 0
fi

cctl job create \
  --project "$PROJECT" --cluster "$CLUSTER" \
  --resource-pool "$RESOURCE_POOL" --image "$IMAGE" \
  --billing-account-id "$BILLING" \
  --gpu 1 --gpu-model h100 --cpu 8 --memory 64 \
  --priority "${PRIORITY:-NORMAL}" \
  --description "Raw decomposition and same-repo donors, H=2048 R=512" \
  --entry "$ENTRY" \
  -o json | tee "${OUT}/submit.json"
