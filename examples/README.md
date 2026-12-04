# Examples

## `decompose_one_cell.py` — recompute a Table 1 cell (CPU, ~1 s, stdlib only)

```bash
python examples/decompose_one_cell.py                       # ICAE pretrained, H=2048, R=128
python examples/decompose_one_cell.py --list                # cells it can recompute
python examples/decompose_one_cell.py --compressor AutoCompressor --setting 1b_r512
python examples/decompose_one_cell.py --compressor "Activation Beacon (ratio=8)" --setting 1a_r512
```

It reads one cell of `results/tables/t1_swe.json`, loads the per-sample rows the
cell's `per_sample` and `selector` fields point to, reruns the decomposition with
the canonical 10k paired bootstrap (seed 42), and prints the recomputed numbers
next to the published ones. The exit code is 0 only if they match exactly.
It covers all 15 cells. `tests/test_examples.py` runs the default cell and
recomputes every cell (means and CIs) against the published table.

Each per-sample row stores the NLL of the target continuation under each arm:

| field in `row["nll"]` | arm ([`docs/method.md`](../docs/method.md)) | what the frozen decoder sees |
|---|---|---|
| `RecentOnly` | Recent | only the recent raw context `R` |
| `GoldMemory` | Gold | memory of the row's own history `M(H)`, then `R` |
| `MismatchMemory` | Mismatch | memory of a donor history `M(H')` (`partner_sample_id`), then `R` |
| `FullContext`, `MeanMemory` | reference arms | not used by the decomposition |

```text
Delta_total   = Recent - Gold
Delta_calib   = Recent - Mismatch
Delta_content = Mismatch - Gold
```

Setting names (`1a_r128`, `1b_r512`, ...) are explained in
[`docs/data.md`](../docs/data.md#window-and-cell-names). To look at other cells,
filter any `results/per_sample/**/per_sample.jsonl` by `task` and `setting` and
pass the rows to `calibrate.stats.summary.summarize_rows`. Activation Beacon
rows carry ratio-specific arms (`Gold@8`, `Mismatch@8`, ...); `select_rows`
keeps the rows that have both and exposes them as `Gold`/`Mismatch`.

The script prints "calibration share of the gain" only when `Delta_total > 0`
and both terms are non-negative; otherwise it prints the signed ratio
`Delta_calib / Delta_total` and says it is not a share.

## `donor_strata.py` — same- vs cross-repo donors (CPU, stdlib only)

```bash
python examples/donor_strata.py
```

The SWE donor rule only asks for a different trajectory. This script splits the
Q-Former cell and every public-compressor SWE cell by whether the donor comes
from the same repository (`org_key`, the instance-id prefix before `__`) and
prints n, Delta_calib, Delta_content and the calibration share per stratum
(means only). These are the numbers in panel (b) of
`figures/fig_donor_staircase`; `tests/test_examples.py` checks them.
