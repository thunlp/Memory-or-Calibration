# Q-Former checkpoint audits

- `audit_qformer_series.py`: pure-inference five-arm audit of a series of
  existing checkpoints (writes `results/per_sample/qformer_step_curves/<series>/`).
- `summarize_step_curves.py`: combine step-level curves into `t6_step_curves.*`.
- `submit_step_curve_one.sh`: one-GPU launch template for a single series.

Training code and checkpoint weights are not included in this release.
`audit_qformer_series.py` asserts that Recent and FullRawWindow exactly match
the canonical audit.
