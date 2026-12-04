# Experiment notes

All numbers live in the JSON files named below; this page only records the
protocol details and caveats needed to read them. Shared conventions (arms,
decomposition, bootstrap) are in `docs/method.md`; data sources and cell names
are in `docs/data.md`.

## Shared conventions

- Intervals: 10,000 paired bootstrap resamples, seed 42, percentile indices
  `int(0.025*(B-1))` and `int(0.975*(B-1))`. Ratios (shares, retention) use the
  numerator and denominator from the same resample.
- A ratio is not reported when its denominator's CI is not strictly positive
  (`*_report` fields; `n_defined` counts resamples where it was defined).
- Shares read as "share of the gain" only when Delta_total > 0 and both terms
  are non-negative. Otherwise (e.g. Gist long context, ICAE instruct at H=4096
  and on Compact-Bench, Gist Alpaca+ calibration) they fall outside [0, 1].
- Windows whose re-tokenized history or recent context is shorter than the cell
  budget are dropped, not padded; this is why n < 256 in many cells.
- `MeanMemory` = the mean memory over the evaluation set of that cell;
  `delta_mean_calib` = Recent - MeanMemory.
- `verdict.label` (`calibration_dominant`, `content_dominant`, `mixed`,
  `no_apparent_gain`) is a descriptive summary computed in
  `calibrate/audit/audit_public_autocompressor.py`, not a second test.
- Absolute NLLs are not comparable across compressors (different tokenizers,
  bases and window lengths); compare decompositions within a compressor.

## Public compressors (Table 1, domain tables)

Data: `results/tables/t1_swe.json`, `results/tables/public_compressor_audit/*`;
per-sample: `results/per_sample/public/*`.

- AutoCompressor: FullContext is scored only when |H|+|R|+|Y| <= 4096 (Llama-2
  native RoPE), so it is null for `1b` and `s2`. RoPE is applied to soft-prefix
  tokens as in the released code (no custom `position_ids`).
- ICAE pretrained and instruction-tuned use the same continuation protocol:
  LoRA on while compressing, adapter off while decoding, memory hidden states
  fed as `inputs_embeds` before R, no `[INST]` and no ae/ft token. Full and
  Recent are therefore identical between the two checkpoints; only the memory
  changes. The native-template case is reported separately (below).
- Llama-2 ICAE is not evaluated: the released zero-weight checkpoint stores its
  323 base tensors as scalar 0.0 and needs the Llama-2-7b-chat base.
- Gist: the Gold NLL of about 6 nats is the continuation loss under the official
  gist mask, not a cache-offset bug (fp32 equivalence 1e-5, `unit_test.json`).
  Scoring is fp32 because the bf16 cache paths differ by 0.029 NLL.
- SWE donors only need a different trajectory. `examples/donor_strata.py`
  splits each SWE cell afterwards by the repository prefix of receiver and
  donor (107-129 cross-repo donors per public cell; 180/76 for the Q-Former);
  it reports means only.
- Gist Alpaca+: the released tokenizer config has empty bos/eos strings (ids
  collapse to 0); scoring restores bos=1, eos=2 as used by SentencePiece and the
  original training code. `MeanMemory` averages gist KVs computed at different
  RoPE phases, so its NLL is not evidence of memory collapse.

## Raw-text reference and retention (fig_retention, tab:retention)

Data: `results/tables/t2_domain.json`, `results/tables/t3_retention.json`,
`results/tables/supplements/{raw_decomposition,retention_and_qformer_raw}/`;
per-sample: `results/per_sample/raw_decomposition/`.

- Domains (all H=2048, R=512): `swe` = SWE 1a_r512; `prose` = Compact-Bench
  s1_r512; `repo` = CodeSearchNet Python; `calls` = Hermes function calling;
  `gsm` = GSM8K. Y = 256 except SWE, where Y is the front of the target and can
  be shorter. LoCoMo is not included.
- RawRecent/RawGold/RawMismatch are recomputed, not copied; RawRecent equals the
  audit Recent and RawGold equals FullContext exactly (`recent_gap`, `full_gap`).
- Compressor-minus-raw differences come from one joint resample whose indices
  are shared across the three differences.
- Same-repo donors (repo domain): windows whose donor character span overlaps
  the receiver's (half-open intervals from tokenizer offsets) are excluded,
  leaving N = 160 of 200 per decoder. Retention for `repo` uses cross-repo donors.
- ICAE instruction-tuned retention reuses the ICAE pretrained raw rows (same
  decoder).

## Gist Alpaca+ raw reference

Data: `results/tables/supplements/gist_raw_reference/`, `t2_domain.json`
(`gist_alpaca_raw`); per-sample: `results/per_sample/gist_raw_reference/`.

- RawGold = `H + <GIST> + R + Y` with no gist mask (identical to FullContext);
  RawMismatch = `H_donor + <GIST> + R + Y`; RawRecent = audit RecentOnly.
- The compressor Gold arm is the gist-KV memory, not FullContext.
- Calibration retention and format bias are not reported: raw Delta_calib < 0.

## ICAE instruction-tuned, native [INST] template (fig4_instruct)

Data: `results/per_sample/icae_native_template/*.json` (SWE H2048 R128, n=233),
rebuilt from the two per-sample files by
`calibrate/audit/native_template_summary.py` (joint paired resample, full-sample
point estimates).

- Template: `<s>[INST]` + memory slots + ft token + R + `[/INST]` + Y; the raw
  reference replaces the slots with the raw history under the same template.
- The template raises Recent NLL (3.410 vs 2.342 without it), which inflates
  Delta_calib. Compare this cell with the main audit only on Delta_content
  (+0.354 here vs +0.335), not on the calibration share.
- rho_content and rho_calib are both about 0.75 and beta crosses 0: the content
  term survives the native template, but the template does not make the
  compressor more content-selective.

## Activation Beacon

Data: `results/tables/beacon_retention_table.json`, `t1_swe.json` (ratio 8);
per-sample: `results/per_sample/beacon/`.

- Checkpoint `namespace-Pt/beacon-qwen-2-7b-instruct` (commit `1f8a0433`, MIT);
  beacon_window = beacon_stride = 2048, beacon_pos = interleave,
  beacon_attn = full-coverage; ratios 8 and 16; fp32 throughout (bf16
  equivalence gaps of 3.1e-2 / 6.8e-2 fail the per-sample raw-equivalence check).
- Sanity gate before scoring (outputs not shipped; rerun with
  `calibrate/compressors/beacon/gate_a_check.py`): max|Recent - RawRecent| = 0.0
  and max|Full - RawGold| = 0.0 (threshold 1e-5); 8K perplexity native =
  lossless = 11.7038; ratio-8 perplexity 12.2263 (+4.5%); the README generation
  example is non-empty.
- Qwen2's stock chat template renders only `content`; SWE assistant turns keep
  actions in `tool_calls`, so 133/245 targets would collapse to `<|im_end|>`.
  Windows are built with a tool-aware template (`build_beacon_windows.py`).
- Coverage after Qwen2 re-tokenization: SWE r512 245/256, r128 246/256,
  Prose 159/200. Decomposition statistics use windows with a donor
  (n = 235 / 237 / 159).
- Gold < Full at r512 ratio 8 has a CI crossing 0 (`gold_minus_full`); at r128
  and on Prose, Gold is significantly worse than Full. Do not read the r512
  point estimate as "compression beats full attention".
- On Prose the raw and compressed calibration shares have opposite signs (and at
  ratio 16 the compressed total gain is not significant), so the
  calibration-share difference is not reported (`*_report` fields).
- Retention, beta and share-difference point estimates are full-sample values;
  their CIs share resample indices across numerator and denominator.
  `calibrate/compressors/beacon/retention_table.py --audit-dir <dir with
  results/per_sample/beacon/*.jsonl>` rebuilds the table.

## Action-level behavior

Data: `results/tables/t4_action.json` (five metrics, iid and trajectory-cluster
CIs); per-sample: `results/per_sample/action_behavior/`.

- Files, one per `t4_action.json` block: `beacon_1a_r512.jsonl` (Beacon r512,
  n=191), `beacon_1a_r128.jsonl` (Beacon r128, n=192) and
  `autocompressor_1a_r512.jsonl` (AutoCompressor r512, n=60). Rerunning
  `export_behavior_metrics.py` on them reproduces `t4_action.json` exactly;
  `tests/test_action.py` checks n, trajectories and arm means.
- Generated text is kept as produced, except that e-mail addresses (and the
  author line around one) that the model reproduced from public repositories
  are replaced by `<redacted-email>` / `<redacted>` (2 fields in
  `beacon_1a_r512.jsonl`). Metrics were computed before redaction and are
  unaffected; `t4_action.json` reads only the stored metrics.
- No action-level primary metric was pre-specified; the write-up narrates
  `tool_name_exact` by choice, so all five metrics are exported.
- Beacon: greedy, up to 256 new tokens, stop at the end-of-turn token.
- AutoCompressor: official uncached greedy, R512, max_new = 96, n = 60;
  exploratory case study only. The KV-cached variant (`--ac-cached` in
  `behavior_arms.py`) is not token-equivalent to the official decoder and must
  not be used.
- Where iid and cluster CIs disagree, significance is not claimed (AC
  argument_key_f1 Gold - Recent); AC tool_call_validity Gold - Mismatch is
  negative under the cluster CI and is reported as such.
- `exact_match` is 0 everywhere: strict string match is at floor at these
  generation lengths, not evidence that arms are equivalent.
- ICAE is not evaluable at the action level: under its official constructions
  it emits QA-style text (`ae_token`) or English prose (`[INST]` + `ft_token`),
  never tool calls (`pilot_icae_*.jsonl`, 8 windows each). ICAE conclusions
  rest on the NLL audit.

## Q-Former raw reference

Data: `results/tables/supplements/qformer_raw_h2k/` (`versus_full32k.json`
holds both the full-history and 2K-history raw decompositions);
`t3_retention.json` (beta); per-sample: `results/per_sample/qformer/retention/`.

- RawGold = `concat(old_ids, recent_ids)` followed by the target. This is not
  the audit's FullRawWindow (`full_raw_ids`, rendered as one window); the two
  differ by up to 0.16 nat per window.
- Same/cross-repo strata use the org prefix (`instance_id.split('__')[0]`) of
  receiver vs donor: 180 cross / 76 same.
- Scoring uses `calibrate/audit/scoring.py` like the drift audit (fp32 cross
  entropy, `logits_to_keep = |Y| + 1`); repeated forwards agree exactly.

## Donor reach and token types

Data: `results/tables/supplements/template_calib/summary.json` (aggregates
only; per-sample rows are not shipped).

- `experiment_b`: AutoCompressor, SWE 1a_r512 (N = 200), with the Mismatch arm
  taken from another SWE trajectory (`same_domain`, the Table 1 cell), from a
  Compact-Bench prose memory (`cross_domain`) or from all-zero vectors (`zero`,
  outside the memory distribution).
- `experiment_a`: the AutoCompressor and ICAE pretrained SWE 2K/512 cells split
  by target token type (skeleton vs content; rules in
  `docs/swe_token_skeleton_rules.md`).

## Q-Former repeated compression and action readout

Data: `results/tables/supplements/qformer_drift/summary.json`; per-sample:
`results/per_sample/qformer/donor_drift/samples.jsonl` (`conditions`).

- `MemoryB` at depth d splits the old history into d pieces and compresses them
  in turn, each step also reading the previous memory; depth 1 is the Table 1
  Gold memory. `cos_m1` is the cosine to the depth-1 memory (0.991 at depth 20,
  where Gold NLL is 0.640 vs 0.616).
- `MemoryA` is the single-pass memory (depth 1 only); its NLL equals `MemoryB`
  at depth 1 for every row.
- Each arm also stores the five action metrics of its greedy next action
  (N = 256). `readout_guard_inputs` holds the paired CIs of Gold minus Mismatch
  and Gold minus Recent; `readout_guard` is a pass/fail summary of them.

## Q-Former step dynamics (appendix)

Data: `results/tables/t6_step_curves.json`; per-sample:
`results/per_sample/qformer_step_curves/`.

- Three series (`original_qformer`, `retrain_s42`, `retrain_s43`) x steps
  50..500 every 50; pure inference on existing checkpoints. Each point asserts
  the 180/76 strata and unchanged Recent/FullRawWindow
  (`fixed_arm_max_abs_*` = 0.0).
- Retention in the text uses fixed denominators from the full-history raw
  reference: rho_content = Delta_content / 0.424, rho_calib = Delta_calib / 0.135.
- The step-500 original point re-scores Mismatch: Recent, Gold and Full match
  `qformer/donor_drift/samples.jsonl` exactly, Mismatch differs by +0.003 on
  average (max 0.10), giving Delta_content +0.005 here vs +0.002 in Table 1.
  Both are near zero.
- Curves are not monotonic (the original series' content term turns negative
  at step 200; retrain_s42 dips at 250) and seeds differ; falling memory cosine
  is not by itself content recovery.
