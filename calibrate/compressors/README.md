# Compressor adapters

The AutoCompressor, ICAE and Gist audits are single scripts in
`calibrate/audit/` (`audit_public_*.py`). This directory holds the Activation
Beacon adapter, which needs more than one file:

| File | Role |
|---|---|
| `beacon/audit_public_beacon.py` | seven-arm Beacon audit (fp32) |
| `beacon/gate_a_check.py`, `beacon/probe_beacon.py` | Gate A: native-vs-lossless equivalence and PPL sanity before scoring |
| `beacon/build_beacon_windows.py` | re-tokenize the audited SWE windows for Qwen2 with tool-aware rendering |
| `beacon/retention_report.py`, `beacon/retention_table.py`, `beacon/recompute_summary.py` | CPU post-processing into the retention table |
| `beacon/deepspeed_stub.py` | inert stub so the remote code imports without deepspeed |
| `beacon/download_beacon_snapshot.py` | resumable checkpoint download |
| `beacon/submit_gate_a.sh`, `beacon/submit_audit.sh` | cluster launch templates |

All scripts require the upstream checkpoint; none is bundled. Pitfalls (fp32,
explicit `position_ids`, tool-aware Qwen2 template) are listed in `docs/env.md`.
