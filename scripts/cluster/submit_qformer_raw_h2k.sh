#!/bin/bash
: "${MOC_ROOT:=$HOME/moc_workspace}"; export MOC_ROOT  # see docs/env.md
set -euo pipefail

ROOT=${MOC_ROOT}/omni-agent-memory
OUT=${ROOT}/outputs/qformer_raw_h2k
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
ENTRY=": > ${LOG}; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; cd ${ROOT}/phase1_text_unit && { ${ROOT}/venvs/g0-tf4463/bin/python -u audit_qformer_raw_h2k.py score; } > ${LOG} 2>&1; rc=\$?; echo \"--- summary (exit \${rc}) ---\"; tail -40 ${LOG}; sleep 120; exit \${rc}"

cctl job create \
  --project "$PROJECT" --cluster "$CLUSTER" \
  --resource-pool "$RESOURCE_POOL" --image "$IMAGE" \
  --billing-account-id "$BILLING" \
  --gpu 1 --gpu-model h100 --cpu 8 --memory 64 \
  --priority "${PRIORITY:-NORMAL}" \
  --description "Q-Former raw decomposition H=2K SWE val" \
  --entry "$ENTRY" \
  -o json | tee "${OUT}/submit.json"