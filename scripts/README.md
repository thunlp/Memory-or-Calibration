# Scripts

- `reproduce.sh`: one-command CPU verification.
- `build_tables.py`: rebuild `t1_swe.json` through `t3_retention.json` and the table manifest (`t4`/`t6` are written by their generator scripts).
- `audit_per_sample_identity.py`: scan all per-sample NLL files for the
  three-way identity.
- `build_data_index.py`: export SWE split IDs and token lengths from a local
  schema-v4 cache.
- `action_behavior/`: action-generation and ICAE-template submission wrappers.
- `cluster/`: historical one-GPU launch templates for the supplementary audits.

All cluster scripts resolve paths under the `MOC_ROOT` environment variable
(default `~/moc_workspace`; see `docs/env.md` for the expected layout). They are
historical cluster launch templates, so job-submission commands may still need
adapting to your scheduler. Every `submit_*.sh` template (here and under
`calibrate/`) takes the scheduler endpoint, project, cluster, pool, image and
billing account from the environment (`CCTL_SERVER`, `PROJECT`, `CLUSTER`,
`RESOURCE_POOL`, `IMAGE`, `BILLING`) and stops if one is unset; the templates
that support `DRY_RUN=1` only print the job and need none of them.
