#!/bin/bash
: "${MOC_ROOT:=$HOME/moc_workspace}"; export MOC_ROOT  # see docs/env.md
# ICAE native [INST] template: ICAE instruction-tuned checkpoint under its native [INST] template.
set -euo pipefail

SUPP=${MOC_ROOT}/Memory-or-Calibration/experiments_supplement
TRACK=${SUPP}/action_behavior
PY=${MOC_ROOT}/omni-agent-memory/venvs/g0-tf4463/bin/python
OUT=${OUT:-${TRACK}/icae_instruct_native_template}
EXTRA_ARGS=${EXTRA_ARGS:-}

# Scheduler settings come from the environment (see scripts/README.md); they are
# only required to submit, so DRY_RUN=1 works without them.
if [ "${DRY_RUN:-0}" != "1" ]; then
  : "${CCTL_SERVER:?set CCTL_SERVER to your scheduler endpoint}" "${PROJECT:?set PROJECT}" \
    "${CLUSTER:?set CLUSTER}" "${RESOURCE_POOL:?set RESOURCE_POOL}" "${IMAGE:?set IMAGE}" "${BILLING:?set BILLING}"
  export CCTL_SERVER CCTL_NO_UPDATE_CHECK=1
fi
mkdir -p "$OUT"

ENTRY=$(cat <<EOS
set -euo pipefail
cd ${TRACK}
${PY} ${TRACK}/scripts/audit_icae_instruct.py --out-dir ${OUT} ${EXTRA_ARGS} 2>&1 | tee ${OUT}/run.log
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
  --description "MemCalib ICAE-ft native [INST] template grid" \
  --entry "$ENTRY" \
  -o json | tee "${OUT}/submit_$(date -u +%Y%m%dT%H%M%SZ).json"
