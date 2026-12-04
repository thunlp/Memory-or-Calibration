#!/usr/bin/env bash
: "${MOC_ROOT:=$HOME/moc_workspace}"; export MOC_ROOT  # see docs/env.md
# One 1xH100 pure-inference step-curve job.
set -Eeuo pipefail

SUPP=${MOC_ROOT}/Memory-or-Calibration/experiments_supplement
TRACK=${SUPP}/qformer_step_curves
PY=${MOC_ROOT}/omni-agent-memory/venvs/g0-tf4463/bin/python

SERIES=${SERIES:?set SERIES}
CHECKPOINT_DIR=${CHECKPOINT_DIR:?set CHECKPOINT_DIR}

# Scheduler settings come from the environment (see scripts/README.md); they are
# only required to submit, so DRY_RUN=1 works without them.
if [ "${DRY_RUN:-0}" != "1" ]; then
  : "${CCTL_SERVER:?set CCTL_SERVER to your scheduler endpoint}" "${PROJECT:?set PROJECT}" \
    "${CLUSTER:?set CLUSTER}" "${RESOURCE_POOL:?set RESOURCE_POOL}" "${IMAGE:?set IMAGE}" "${BILLING:?set BILLING}"
  export CCTL_SERVER CCTL_NO_UPDATE_CHECK=1
fi
mkdir -p "${TRACK}/step_audits" "${TRACK}/logs"

ENTRY=$(cat <<EOS
set -Eeuo pipefail
cd ${TRACK}
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
${PY} ${TRACK}/scripts/audit_qformer_series.py \
  --series ${SERIES} \
  --checkpoint-dir ${CHECKPOINT_DIR} \
  --output-dir ${TRACK}/step_audits/${SERIES} \
  2>&1 | tee ${TRACK}/logs/${SERIES}.log
EOS
)

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "$ENTRY"
  exit 0
fi

cctl job create \
  --project "$PROJECT" --cluster "$CLUSTER" \
  --resource-pool "$RESOURCE_POOL" --image "$IMAGE" \
  --billing-account-id "$BILLING" \
  --gpu 1 --gpu-model h100 --cpu 16 --memory 128 \
  --priority "${PRIORITY:-NORMAL}" \
  --description "MemCalib Q-Former step curve: ${SERIES} existing checkpoints" \
  --entry "$ENTRY" \
  -o json | tee "${TRACK}/submit_${SERIES}_$(date -u +%Y%m%dT%H%M%SZ).json"
