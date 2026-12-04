# Method

## Five arms

NLL below is the mean negative log-likelihood (in nats) of the target tokens `Y`
under the frozen decoder. For each evaluation window:

- `Recent`: the frozen decoder sees only the recent raw context `R`.
- `Gold`: the decoder sees the matched history memory `M(H)` followed by `R`.
- `Mismatch`: the decoder sees a donor trajectory memory `M(H')` followed by `R`.
- `FullRawWindow`: the decoder sees the raw history and recent context without compression.
- `Raw*` (`RawRecent`, `RawGold`, `RawMismatch`): the same three arms with the
  history given as raw text instead of compressed memory (`RawGold` uses the
  window's own history, `RawMismatch` the donor's); they define retention.

The mismatch donor is selected by a forward ring scan to the first different
`group_id`. Experiments using the same/cross-repo strata convention (the
appendix table labelled `tab:a-strata`) instead
read `conditions.MismatchMemory.mismatch_partner_sample` from
`donor_drift/samples.jsonl`; that convention yields exactly 180 cross-repo and
76 same-repo windows.

## Decomposition

For every sample, target-token NLL is averaged within the target and then
macro-averaged over windows:

```text
Delta_total   = mean_i[NLL_i(Recent) - NLL_i(Gold)]
Delta_calib   = mean_i[NLL_i(Recent) - NLL_i(Mismatch)]
Delta_content = mean_i[NLL_i(Mismatch) - NLL_i(Gold)]
```

The identity is exact by construction. Positive values mean the named memory
is better than its comparator.

## Intervals

All published intervals use 10,000 paired bootstrap resamples, seed 42, and the
2.5%/97.5% percentiles; point estimates are computed on the full sample. Ratio
intervals use the numerator and denominator from the same resample:

```text
share_calib = sum_i Delta_calib_i / sum_i Delta_total_i
rho_content = Delta_content / raw_Delta_content
rho_calib   = Delta_calib / raw_Delta_calib
beta        = rho_calib - rho_content
```

For correlated windows, `cluster_bootstrap_ci` resamples whole trajectories and
retains every window in each selected trajectory.

## Controls

The Q-Former keeps the decoder frozen and trains only the external
single-layer Q-Former with the unweighted sum of a knowledge-distillation (KD)
loss and the target cross-entropy (CE). Training code and checkpoints
are not included in this release; the released per-step audit outputs
(`results/per_sample/qformer_step_curves/`) are what the step-dynamics
appendix is built from.
