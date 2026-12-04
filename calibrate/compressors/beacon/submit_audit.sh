#!/bin/bash
: "${MOC_ROOT:=$HOME/moc_workspace}"; export MOC_ROOT  # see docs/env.md
# Beacon audit main grid: 7-arm Beacon audit on 1xH100 (only run after Gate A passes).
set -euo pipefail

SUPP=${MOC_ROOT}/Memory-or-Calibration/experiments_supplement
TRACK=${SUPP}/beacon
SCRIPTS=${TRACK}/scripts
OUT=${TRACK}/audit_20261125
MODEL_DIR=${MODEL_DIR:-${MOC_ROOT}/compressors/beacon-qwen-2-7b-instruct}
PY=${MOC_ROOT}/omni-agent-memory/venvs/g0-tf4463/bin/python
SETTINGS="${SETTINGS:-1a_r512,1a_r128,s1_r512}"
RATIOS="${RATIOS:-8,16}"
LIMIT="${LIMIT:-0}"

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
export PYTHONPATH=${TRACK}/vendor\${PYTHONPATH:+:\$PYTHONPATH}
${PY} ${SCRIPTS}/audit_public_beacon.py --model-dir ${MODEL_DIR} --out-dir ${OUT} \
  --settings ${SETTINGS} --ratios ${RATIOS} --limit ${LIMIT} 2>&1 | tee ${OUT}/audit_run.log
EOS
)

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "$ENTRY"
  exit 0
fi

if [ "${GATE_CHECK:-1}" = "1" ]; then
  "$PY" - "$TRACK/gate_a/gate_a_status.json" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f"Gate A status missing: {path}")
status = json.loads(path.read_text())
if status.get("verdict") != "pass":
    raise SystemExit(f"Gate A is {status.get('verdict')!r}; refusing to run Beacon audit")
print("gate A pass; proceeding")
PY
fi

cctl job create \
  --project "$PROJECT" --cluster "$CLUSTER" \
  --resource-pool "$RESOURCE_POOL" --image "$IMAGE" \
  --billing-account-id "$BILLING" \
  --gpu 1 --gpu-model h100 --cpu 16 --memory 128 \
  --priority "${PRIORITY:-NORMAL}" \
  --description "MemCalib Beacon 7-arm audit (ratios ${RATIOS})" \
  --entry "$ENTRY" \
  -o json | tee "${OUT}/submit_audit_$(date -u +%Y%m%dT%H%M%SZ).json"
