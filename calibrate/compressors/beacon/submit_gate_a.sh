#!/bin/bash
: "${MOC_ROOT:=$HOME/moc_workspace}"; export MOC_ROOT  # see docs/env.md
# Gate A: offline Activation Beacon sanity + equivalence checks on 1xH100.
#
# No network is used: the checkpoint is pre-staged on shared GPFS by
# calibrate/compressors/beacon/download_beacon_snapshot.py, and the released repo ships its own
# modelling code (trust_remote_code), so FlagEmbedding is not required.
set -euo pipefail

SUPP=${MOC_ROOT}/Memory-or-Calibration/experiments_supplement
TRACK=${SUPP}/beacon
SCRIPTS=${TRACK}/scripts
OUT=${TRACK}/gate_a
MODEL_DIR=${MODEL_DIR:-${MOC_ROOT}/compressors/beacon-qwen-2-7b-instruct}
PY=${MOC_ROOT}/omni-agent-memory/venvs/g0-tf4463/bin/python

# Scheduler settings come from the environment (see scripts/README.md); they are
# only required to submit, so DRY_RUN=1 works without them.
if [ "${DRY_RUN:-0}" != "1" ]; then
  : "${CCTL_SERVER:?set CCTL_SERVER to your scheduler endpoint}" "${PROJECT:?set PROJECT}" \
    "${CLUSTER:?set CLUSTER}" "${RESOURCE_POOL:?set RESOURCE_POOL}" "${IMAGE:?set IMAGE}" "${BILLING:?set BILLING}"
  export CCTL_SERVER CCTL_NO_UPDATE_CHECK=1
fi

preflight() {
  "$PY" - "$MODEL_DIR" >&2 <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
need = ["config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
        "modeling_beacon.py", "modeling_qwen2.py", "modeling_utils.py", "configuration_qwen2.py"]
missing = [name for name in need if not (root / name).is_file()]
index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
shards = sorted(set(index.values()))
bad = []
for shard in shards:
    path = root / shard
    if not path.is_file():
        bad.append(f"{shard}: missing")
    elif path.stat().st_size < 1_000_000_000 and shard.endswith("00004-of-00004.safetensors"):
        pass
    elif path.with_suffix(path.suffix + ".parts").is_dir():
        bad.append(f"{shard}: download incomplete (.parts present)")
if missing or bad:
    raise SystemExit(f"preflight failed: missing={missing} bad={bad}")
print(json.dumps({"preflight": "ok", "model_dir": str(root), "shards": shards,
                  "bytes": {s: (root / s).stat().st_size for s in shards}}, indent=2))
PY
}

if [ "${PREFLIGHT_ONLY:-0}" = "1" ]; then
  preflight
  exit 0
fi

mkdir -p "$OUT"
ENTRY=$(cat <<EOS
set -euo pipefail
cd ${TRACK}
export PYTHONPATH=${TRACK}/vendor\${PYTHONPATH:+:\$PYTHONPATH}
${PY} ${SCRIPTS}/gate_a_check.py --model-dir ${MODEL_DIR} --out-dir ${OUT}/smoke --smoke 2>&1 | tee ${OUT}/gate_a_smoke.log
${PY} ${SCRIPTS}/gate_a_check.py --model-dir ${MODEL_DIR} --out-dir ${OUT} 2>&1 | tee ${OUT}/gate_a_run.log
EOS
)

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "$ENTRY"
  exit 0
fi

preflight

cctl job create \
  --project "$PROJECT" --cluster "$CLUSTER" \
  --resource-pool "$RESOURCE_POOL" --image "$IMAGE" \
  --billing-account-id "$BILLING" \
  --gpu 1 --gpu-model h100 --cpu 16 --memory 128 \
  --priority "${PRIORITY:-NORMAL}" \
  --description "MemCalib Gate A: Beacon PPL + Raw equivalence (offline checkpoint)" \
  --entry "$ENTRY" \
  -o json | tee "${OUT}/submit_gate_a_$(date -u +%Y%m%dT%H%M%SZ).json"
