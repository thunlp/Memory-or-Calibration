# Per-sample result layout

| Directory | Source cells |
|---|---|
| `public/autocompressor/` | AutoCompressor SWE, Compact-Bench, LoCoMo |
| `public/icae_pretrained/` | ICAE pretrained |
| `public/icae_instruct/` | ICAE instruction-tuned |
| `public/gist/` | Gist SWE and natural text |
| `public/gist_alpaca/` | Gist Alpaca+ |
| `qformer/donor_drift/` | Q-Former five-arm SWE audit |
| `qformer/retention/` | Q-Former raw-text decomposition |
| `raw_decomposition/` | raw-text references for AutoCompressor/ICAE |
| `domain_spectrum/` | repository/code, calls and GSM diagnostics |
| `gist_raw_reference/` | Gist Alpaca+ raw reference |
| `beacon/` | Activation Beacon seven-arm audit, ratios 8 and 16 (fp32) |
| `qformer_step_curves/retrain_endpoints/` | two 500-step retrain endpoint audits (Q-Former step dynamics; also the `--baseline-samples` input of `calibrate/qformer/audit_qformer_series.py`) |
| `action_behavior/` | action-level generations: Beacon r512 and r128, AutoCompressor r512 (n=60), and the two ICAE 8-sample pilots (see `results/reports/README.md`) |
| `icae_native_template/` | ICAE native-template and raw-reference audits |
| `qformer_step_curves/` | thirty Q-Former step audits |

Some original files use different key names. `calibrate/stats/summary.py`
normalizes them to the canonical `(recent, gold, mismatch)` triplet.
