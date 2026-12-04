#!/bin/bash
: "${MOC_ROOT:=$HOME/moc_workspace}"; export MOC_ROOT  # see docs/env.md
# action-level: action-level (greedy) comparison for one compressor, 8xH100 sharded.
#   COMPRESSOR=icae_pre bash submit_behavior.sh
#   COMPRESSOR=icae_ft  bash submit_behavior.sh
#   COMPRESSOR=beacon SETTINGS=1a_r512,1a_r128 bash submit_behavior.sh
set -euo pipefail

SUPP=${MOC_ROOT}/Memory-or-Calibration/experiments_supplement
TRACK=${SUPP}/action_behavior
PY=${MOC_ROOT}/omni-agent-memory/venvs/g0-tf4463/bin/python
COMPRESSOR="${COMPRESSOR:-icae_pre}"
GPUS="${GPUS:-8}"
if [ "$GPUS" -le 1 ]; then CPU="${CPU:-16}"; MEM="${MEM:-128}"
elif [ "$GPUS" -le 2 ]; then CPU="${CPU:-32}"; MEM="${MEM:-256}"
else CPU="${CPU:-64}"; MEM="${MEM:-512}"; fi
SETTINGS="${SETTINGS:-1a_r512,1a_r128}"
MAX_SAMPLES="${MAX_SAMPLES:-200}"
MAX_NEW="${MAX_NEW:-256}"
AC_CACHED="${AC_CACHED:-0}"
OUT="${OUT:-${TRACK}/behavior/${COMPRESSOR}}"

# Scheduler settings come from the environment (see scripts/README.md); they are
# only required to submit, so DRY_RUN=1 works without them.
if [ "${DRY_RUN:-0}" != "1" ]; then
  : "${CCTL_SERVER:?set CCTL_SERVER to your scheduler endpoint}" "${PROJECT:?set PROJECT}" \
    "${CLUSTER:?set CLUSTER}" "${RESOURCE_POOL:?set RESOURCE_POOL}" "${IMAGE:?set IMAGE}" "${BILLING:?set BILLING}"
  export CCTL_SERVER CCTL_NO_UPDATE_CHECK=1
fi
mkdir -p "$OUT"

AC_FLAG=""
[ "$AC_CACHED" = "1" ] && AC_FLAG="--ac-cached"

ENTRY=$(cat <<EOS
set -euo pipefail
export PATH=${SUPP}/qformer_step_curves/scripts/bin\${PATH:+:\$PATH}
export PYTHONNOUSERSITE=1
export PYTHONPATH=${SUPP}/beacon/vendor\${PYTHONPATH:+:\$PYTHONPATH}
cd ${TRACK}
torchrun --standalone --nproc-per-node ${GPUS} ${TRACK}/scripts/behavior_arms.py ${AC_FLAG} \
  --compressor ${COMPRESSOR} --settings ${SETTINGS} --max-samples ${MAX_SAMPLES} \
  --max-new ${MAX_NEW} --out-dir ${OUT} 2>&1 | tee ${OUT}/run.log
${PY} ${TRACK}/scripts/behavior_arms.py --compressor ${COMPRESSOR} --settings ${SETTINGS} \
  --max-samples ${MAX_SAMPLES} --max-new ${MAX_NEW} --out-dir ${OUT} --merge-only \
  2>&1 | tee -a ${OUT}/run.log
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
  --gpu "$GPUS" --gpu-model h100 --cpu "$CPU" --memory "$MEM" \
  --priority "${PRIORITY:-NORMAL}" \
  --description "MemCalib action behavior: ${COMPRESSOR} ${SETTINGS}" \
  --entry "$ENTRY" \
  -o json | tee "${OUT}/submit_$(date -u +%Y%m%dT%H%M%SZ).json"
