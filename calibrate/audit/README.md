# Audit entry points

| Script | Role |
|---|---|
| `audit_public_autocompressor.py` | AutoCompressor five-arm audit |
| `audit_public_icae.py` | ICAE pretrained/instruct audit |
| `audit_public_gist.py` | Gist long-context audit |
| `audit_public_gist_alpaca.py` | Gist Alpaca+ compressor arm |
| `audit_raw_decomposition.py` | raw-text decomposition |
| `audit_retention_and_qformer_raw.py` | retention/Q-Former raw reference |
| `audit_qformer_raw_h2k.py` | Q-Former 2K-history ablation |
| `audit_gist_raw_reference.py` | Gist raw reference |
| `audit_domain_spectrum.py` | packed domain diagnostics |
| `audit_token_type_calib.py` | skeleton/content token split |
| `audit_unit_eligibility.py` | window eligibility diagnostics |
| `qformer_drift_eval.py` | five-arm Q-Former evaluation |
| `audit_metrics.py` | paired bootstrap intervals and drift-row summary (shared) |
| `behavior_eval.py` | five action-level metrics |
| `unit_data.py`, `modeling.py` | schema-v4 data and the Q-Former memory module (inference only) |
| `scoring.py` | shared target-token NLL scoring for the Q-Former audits |
| `behavior_arms.py`, `export_behavior_metrics.py` | action-level arms and metric export (`t4_action.json`) |

Scripts still encode the execution machine's original data/checkpoint paths in
some places. Override those paths before a fresh run; the checked-in results do
not require re-scoring.
