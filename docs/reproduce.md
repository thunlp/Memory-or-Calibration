# Reproduction

## CPU-only, no weights

```bash
bash scripts/reproduce.sh                 # standard library only; no install needed
python examples/decompose_one_cell.py     # recompute one t1_swe.json cell, compare with the table
python examples/donor_strata.py           # same/cross-repo donor split (fig_donor_staircase b)
```

`reproduce.sh` (about one minute) runs the unit tests, rebuilds
`t1_swe.json` through `t3_retention.json` and both manifests in place, checks
the per-row identity `total = calib + content` in every per-sample NLL file,
and rebuilds the following into a temp dir, comparing each byte for byte with
the checked-in file:

| Output | Generator | Input |
|---|---|---|
| `t4_action.json` | `calibrate/audit/export_behavior_metrics.py` | `results/per_sample/action_behavior/{beacon_1a_r512,beacon_1a_r128,autocompressor_1a_r512}.jsonl` |
| `t6_step_curves.{json,csv,md}` | `calibrate/qformer/summarize_step_curves.py` | `results/per_sample/qformer_step_curves/*/step_curve.json` |
| `beacon_retention_table.json` | `calibrate/compressors/beacon/retention_table.py --audit-dir <dir>` | `results/per_sample/beacon/per_sample_*.jsonl` |
| `icae_native_template/*.json` (3 summaries) | `calibrate/audit/native_template_summary.py --out-dir <dir>` | `results/per_sample/icae_native_template/*_per_sample.jsonl` |
| `supplements/qformer_drift/summary.json` | `calibrate/qformer/summarize_drift.py --out <path>` | `results/per_sample/qformer/donor_drift/samples.jsonl` |

In a git checkout it also fails if any tracked file under `results/` changed.
Set `PYTHON=/path/to/python` to choose the interpreter (default `python3`).
The byte-for-byte checks have been run on Python 3.11 and 3.12.

## Full audits

Full scoring needs the original datasets and compressor weights. Run from
`calibrate/audit/` after setting the paths in the relevant script:

| Result | Entry point |
|---|---|
| AutoCompressor four SWE + natural-text cells | `audit_public_autocompressor.py` |
| ICAE pretrained / instruct | `audit_public_icae.py` |
| Gist long-context / Alpaca+ | `audit_public_gist.py`, `audit_public_gist_alpaca.py` |
| Raw text reference | `audit_raw_decomposition.py` |
| Retention/format bias | `audit_retention_and_qformer_raw.py` |
| Domain spectrum | `audit_domain_spectrum.py` |
| Q-Former 2K raw-history ablation | `audit_qformer_raw_h2k.py` |
| Gist Alpaca+ raw reference | `audit_gist_raw_reference.py` |

## Q-Former

Checkpoint auditing lives in `calibrate/qformer/` (no training code is released):

```bash
python calibrate/qformer/audit_qformer_series.py \
  --series original_qformer \
  --checkpoint-dir /path/to/checkpoints \
  --baseline-samples results/per_sample/qformer_step_curves/retrain_endpoints/s42/per_sample.jsonl \
  --output-dir results/per_sample/qformer_step_curves/original_qformer
```

`--baseline-samples` (the default) supplies the fixed RecentOnly and
FullRawWindow arms; every step must reproduce them exactly.

The published step-curve audit uses the frozen,
`phase1_v2eval11_shared_v4_32k/samples_v4.pt` validation set and the drift donor.
It asserts 180 cross-repo / 76 same-repo and unchanged Recent/FullRaw rows.

## Appendices

- Protocol details and caveats for every experiment are in
  `results/reports/README.md`.
- The action-level evaluator is `calibrate/audit/behavior_eval.py`.
- The Q-Former step-curve summary is `results/tables/t6_step_curves.json`.
