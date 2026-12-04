# Figures

The figures of the blog post and the paper draft, as PDF (vector) and PNG.
File names keep the draft's figure numbers, so gaps in the numbering are
expected. Every value drawn comes from the files listed in the last column;
the plotting scripts themselves are not shipped.

| File | Used as | Content | Data |
|---|---|---|---|
| `fig1_decomposition` | blog Fig. 1; paper | Recent / Mismatch / Gold NLL bars: (a) AutoCompressor, SWE H=2K R=128; (b) Gist, Alpaca+ | `results/tables/t1_swe.json`; `results/tables/public_compressor_audit/gist_llama_7b_alpaca/summary.json` |
| `fig_raw` | blog Fig. 2; paper | raw-text reference vs compressed decomposition: (a) AutoCompressor and (b) ICAE pretrained on five domains (H=2K, R=512); (c) Q-Former (32K / last-2K raw history) and Gist (Alpaca+) | `t2_domain.json` (`raw_decomposition`, `gist_alpaca_raw`); `results/tables/supplements/qformer_raw_h2k/versus_full32k.json` |
| `fig_donor_staircase` | blog Fig. 3; paper `fig:staircase` | (a) AutoCompressor SWE 2K/512 with donors of different reach (own, another SWE trajectory, Compact-Bench prose, all-zero vectors); (b) SWE cells split by cross- vs same-repo donor | (a) `results/tables/supplements/template_calib/summary.json` (`experiment_b`); (b) `python examples/donor_strata.py` |
| `fig_s1_token_type` | blog Fig. S1 | SWE 2K/512 decomposition on skeleton vs content target tokens | `template_calib/summary.json` (`experiment_a`); token rules in `docs/swe_token_skeleton_rules.md` |
| `fig5_token_donor` | paper appendix | the two panels above in one figure: (a) token types, (b) AutoCompressor donor sources | as for `fig_s1_token_type` and `fig_donor_staircase` (a) |
| `fig_retention` | blog Fig. 4; paper | compressor vs raw-text content term (a) and calibration term (b), all compressors | `results/tables/t3_retention.json`, `t2_domain.json` (`gist_alpaca_raw`), `results/tables/beacon_retention_table.json` (ratio 8) |
| `fig2_swe` | blog Fig. S2 | SWE decomposition bars with calibration share for the 13 Table 1 cells with a positive total gain (ICAE instruct at H=4K, where Delta_total < 0, is left out) | `t1_swe.json` |
| `fig4_instruct` | blog Fig. 5; paper | ICAE instruction-tuned vs pretrained: (a) SWE H=2K totals and content terms; (b) paired content difference in all 10 settings | `t1_swe.json`; `results/tables/public_compressor_audit/{icae_mistral_7b,icae_mistral_7b_ft}/summary.json` (per-sample: `results/per_sample/public/icae_*`) |
| `fig_qformer_steps` | blog Fig. 6; paper `fig:qformer-steps` | Q-Former checkpoints every 50 steps (50..500, N=256): (a) Gold and Mismatch NLL; (b) decomposition with trajectory-cluster CIs. The PDF is the paper version, whose legend also marks the two retrained seeds' content endpoints (+0.029/+0.039); the PNG is the blog version without them | `results/tables/t6_step_curves.json` (all three step series) |
| `fig6_cosine` | blog Fig. S3; paper appendix | cross-sample memory cosine vs calibration share (AutoCompressor, ICAE pretrained, ICAE instruct) | `geometry.cosine_offdiag_mean` and the decompositions in `public_compressor_audit/{autocompressor_llama2_7b,icae_mistral_7b,icae_mistral_7b_ft}/` |
