# Provenance

This file records where the shipped code and derived outputs came from and
their source timestamps, so that a result can be traced back to the run that
produced it. For the runnable `MOC_ROOT` layout, see `docs/env.md`.

## Source checkouts

Paths are relative to the authors' working tree.

| Material | Source |
|---|---|
| Public audit code | `Memory-or-Calibration/mismatch_audit/` |
| Secondary audit code | `Memory-or-Calibration/experiments_supplement/` |
| Q-Former training/checkpoints | `omni-agent-memory/outputs/phase1_qformer_v2eval11_32k_s500/` |
| Public compressor per-sample outputs | `omni-agent-memory/outputs/public_compressor_audit/` |
| Raw-text decomposition | `omni-agent-memory/outputs/raw_decomposition/` |
| Retention/Q-Former raw | `omni-agent-memory/outputs/retention_and_qformer_raw/` |
| Domain spectrum | `omni-agent-memory/outputs/domain_spectrum/` |
| Gist raw reference | `omni-agent-memory/outputs/gist_raw_reference/` |
| Beacon audit | `Memory-or-Calibration/experiments_supplement/beacon/` |
| Q-Former retrain audits | `Memory-or-Calibration/experiments_supplement/qformer_step_curves/` |
| Action audits | `Memory-or-Calibration/experiments_supplement/action_behavior/` |
| ICAE native template | `Memory-or-Calibration/experiments_supplement/action_behavior/icae_instruct_native_template_raw/` |
| Q-Former step curves | `Memory-or-Calibration/experiments_supplement/qformer_step_curves/step_audits/` |

## Date

- Files were collected from the authors' working tree on 2026-12-02, in their
  on-disk state.
- Generated: `2026-12-02T10:04:09Z` (UTC).

## Key file timestamps

| File | Source modification time |
|---|---|
| `mismatch_audit/audit_public_autocompressor.py` | 2026-11-11 08:09:00 UTC |
| AutoCompressor per-sample output | 2026-11-11 09:13:40 UTC |
| Q-Former retention per-sample output | 2026-11-16 12:22:13 UTC |
| Beacon per-sample output | 2026-11-25 08:54:18 UTC |
| Q-Former retrain drift audits | 2026-11-26 08:14 UTC batch |
| Q-Former step curves | 2026-12-01 09:49-09:51 UTC |

## What is included

- No model weights (`.pt`, `.safetensors`, `.bin`).
- No raw Compact-Bench, LoCoMo, Alpaca+, CodeSearchNet, Hermes or GSM8K text.
- No raw training caches; only derived identifiers, token counts and results.
- The dataset index omits absolute source paths.
- `SHA256SUMS` covers every file in this repository except itself.
