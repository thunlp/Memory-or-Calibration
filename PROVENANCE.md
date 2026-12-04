# Provenance

Generated from the internal source tree on 2026-12-02. This file records the
origin of the checked-in code and derived outputs. **It contains internal
paths (redacted as `<cluster>`); it records where artifacts came from, not
how to run them. See `docs/env.md` for the runnable `MOC_ROOT` layout.**

## Source checkouts

| Material | Source |
|---|---|
| Public audit code | `<cluster>/Memory-or-Calibration/mismatch_audit/` |
| Secondary audit code | `<cluster>/Memory-or-Calibration/experiments_supplement/` |
| Q-Former training/checkpoints | `<cluster>/omni-agent-memory/outputs/phase1_qformer_v2eval11_32k_s500/` |
| Public compressor per-sample outputs | `<cluster>/omni-agent-memory/outputs/public_compressor_audit/` |
| Raw-text decomposition | `<cluster>/omni-agent-memory/outputs/raw_decomposition/` |
| Retention/Q-Former raw | `<cluster>/omni-agent-memory/outputs/retention_and_qformer_raw/` |
| Domain spectrum | `<cluster>/omni-agent-memory/outputs/domain_spectrum/` |
| Gist raw reference | `<cluster>/omni-agent-memory/outputs/gist_raw_reference/` |
| Beacon audit | `<cluster>/Memory-or-Calibration/experiments_supplement/beacon/` |
| Q-Former retrain audits | `<cluster>/Memory-or-Calibration/experiments_supplement/qformer_step_curves/` |
| Action audits | `<cluster>/Memory-or-Calibration/experiments_supplement/action_behavior/` |
| ICAE native template | `<cluster>/Memory-or-Calibration/experiments_supplement/action_behavior/icae_instruct_native_template_raw/` |
| Q-Former step curves | `<cluster>/Memory-or-Calibration/experiments_supplement/qformer_step_curves/step_audits/` |

## Git and time

- The collection was taken from the internal worktree in its on-disk state
  (including files that were uncommitted there), not reconstructed from an
  internal Git history.
- Generated: `2026-12-02T10:04:09Z` (UTC).
- Host: cluster filesystem under `<cluster>`.

## Key file timestamps

| File | Source modification time |
|---|---|
| `mismatch_audit/audit_public_autocompressor.py` | 2026-11-11 08:09:00 UTC |
| AutoCompressor per-sample output | 2026-11-11 09:13:40 UTC |
| Q-Former retention per-sample output | 2026-11-16 12:22:13 UTC |
| Beacon per-sample output | 2026-11-25 08:54:18 UTC |
| Q-Former retrain drift audits | 2026-11-26 08:14 UTC batch |
| Q-Former step curves | 2026-12-01 09:49-09:51 UTC |

## Packaging policy

- No model weights (`.pt`, `.safetensors`, `.bin`) are included.
- No raw Compact-Bench, LoCoMo, Alpaca+, CodeSearchNet, Hermes or GSM8K corpora.
- No raw training caches; only derived identifiers, token counts and results.
- The dataset index intentionally omits absolute source paths.
- `SHA256SUMS` covers every file in `release/` except itself.
