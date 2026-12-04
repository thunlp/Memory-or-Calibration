# Table files

| File | Used by | Contents |
|---|---|---|
| `t1_swe.json` | blog main table; paper Table 1 / appendix | SWE cells: Q-Former, AutoCompressor (2K/4K × 128/512), ICAE pretrained and instruct, Beacon ratio-8 |
| `t2_domain.json` | blog domain section; paper Tables 2–5 | raw-text decomposition, six-domain spectrum, Gist Alpaca+ reference |
| `t3_retention.json` | `fig_retention`; paper `tab:retention` | content/calibration retention rates, paired gaps, format bias |
| `t4_action.json` | paper `tab:a-action`, Beacon and AutoCompressor rows | five action metrics with iid and cluster CIs (written by `calibrate/audit/export_behavior_metrics.py`); the paper's Q-Former row of `tab:a-action` comes from `results/tables/supplements/qformer_drift/summary.json` (`behavior`) |
| `t6_step_curves.json` | paper appendix (Q-Former step dynamics) | 30 Q-Former checkpoint summaries (written by `calibrate/qformer/summarize_step_curves.py`) |
| `beacon_retention_table.json` | `fig_retention`; Beacon supplement | Beacon retention, format bias and calibration-share difference (written by `calibrate/compressors/beacon/retention_table.py`) |
| `swe_windows_index.jsonl` | data appendix | SWE split IDs and token counts |
| `t6_step_curves.csv`, `t6_step_curves.md` | human-readable views | same data as `t6_step_curves.json` |
| `table_manifest.json` | machine-readable index | place in the write-up, generator, build type and inputs of every table file |

There is no `t5`: that table belongs to a separate study and is not part of
this release. The numbering follows the original internal
tables and is kept so that numbers in the write-up stay traceable.

`public_compressor_audit/` holds the run-level summaries (bootstrap output,
run config, sha256, unit tests) behind `t1_swe.json`. `supplements/` holds the
per-experiment summaries behind `t2_domain.json` and `t3_retention.json`.
`scripts/build_tables.py` writes `t1`–`t3` and `table_manifest.json`. Only the
Q-Former and Beacon cells of `t1` are recomputed from per-sample rows there; the
AutoCompressor and ICAE cells of `t1` and all of `t2`/`t3` are assembled from
the audit summaries in `public_compressor_audit/` and `supplements/` (the
per-sample rows behind them are under `results/per_sample/`;
`examples/decompose_one_cell.py` recomputes any `t1` cell from them). `t4`,
`t6` and `beacon_retention_table.json` come from their own generators, which
`scripts/reproduce.sh` reruns and compares byte for byte.

Write-up labels: `tab:retention` is the retention/format-bias table;
`tab:a-strata` is the appendix table that splits the Q-Former SWE cell into
same-repo and cross-repo donor strata.
