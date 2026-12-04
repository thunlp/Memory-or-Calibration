#!/usr/bin/env bash
# CPU-only verification (standard library only, about 1 minute):
#   1. unit tests;
#   2. rebuild t1-t3, the table manifest and the per-sample manifest in place;
#   3. per-row identity check over every per-sample NLL file;
#   4. rebuild t4, t6, the Beacon retention table, the ICAE native-template
#      summaries and the Q-Former repeated-compression summary into a temp
#      dir and compare them byte for byte with the checked-in files
#      (run on Python 3.11 and 3.12).
set -Eeuo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$(command -v python3 || command -v python)}"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

"$PY" -m unittest discover -s tests -v
"$PY" scripts/build_tables.py
"$PY" scripts/build_results_manifest.py
"$PY" scripts/audit_per_sample_identity.py

"$PY" calibrate/audit/export_behavior_metrics.py --out "$TMP/t4_action.json" >/dev/null
cmp "$TMP/t4_action.json" results/tables/t4_action.json

"$PY" calibrate/qformer/summarize_step_curves.py --out "$TMP/t6_step_curves.json" >/dev/null
for ext in json csv md; do cmp "$TMP/t6_step_curves.$ext" "results/tables/t6_step_curves.$ext"; done

mkdir "$TMP/beacon"
cp results/per_sample/beacon/per_sample_*.jsonl "$TMP/beacon/"
"$PY" calibrate/compressors/beacon/retention_table.py --audit-dir "$TMP/beacon" >/dev/null
cmp "$TMP/beacon/retention_table.json" results/tables/beacon_retention_table.json

"$PY" calibrate/audit/native_template_summary.py --out-dir "$TMP/native"
for f in native_template_summary native_template_raw_summary raw_reference_bootstrap; do
  cmp "$TMP/native/$f.json" "results/per_sample/icae_native_template/$f.json"
done

"$PY" calibrate/qformer/summarize_drift.py --out "$TMP/qformer_drift_summary.json"
cmp "$TMP/qformer_drift_summary.json" results/tables/supplements/qformer_drift/summary.json

# In a git checkout, the in-place rebuilds must not change any tracked file.
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git diff --exit-code --stat -- results/
fi
echo "CPU-only reproduction checks passed."
