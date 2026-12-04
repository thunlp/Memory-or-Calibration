<div align="center">

# Memory or Calibration?

**Do context compressors actually use each instance's history? We run the same NLL audit on AutoCompressor, ICAE, Gist, Activation Beacon and a Q-Former, and release the code, window indices and per-sample results.**

[中文](README-cn.md) · [Blog (English)](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-42c5ee982aa9800eadd9c772c8d041c1) · [博客 (中文)](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-4295ee982aa981bc8eeeff66c5c80b73) · [Method](docs/method.md) · [Reproduce](docs/reproduce.md) · [Data](docs/data.md)

</div>

- **Question**: a compressor's apparent NLL gain may come from *calibration* — swapping in an unrelated trajectory's memory works almost as well — or from *instance content*, where only the matched trajectory's memory helps. This repository separates the two.
- **Method**: [`docs/method.md`](docs/method.md) — the five conditions, how the gain splits, the paired bootstrap, and where each piece lives in the code.
- **Reproduce**: [`docs/reproduce.md`](docs/reproduce.md) — CPU self-check and full-audit instructions.
- **Data**: [`docs/data.md`](docs/data.md) — how windows are cut, what the fields mean, and where the upstream weights and corpora come from.
- **Environment**: [`docs/env.md`](docs/env.md) — pinned environment and the `MOC_ROOT` path layout.

## The decomposition

```text
Delta_total   = NLL(Recent) - NLL(Gold)       apparent gain from adding compressed memory
Delta_calib   = NLL(Recent) - NLL(Mismatch)   gain that an unrelated trajectory's memory also gives
Delta_content = NLL(Mismatch) - NLL(Gold)     gain that needs the matched trajectory's memory
```

`Delta_total = Delta_calib + Delta_content` holds exactly (identity residual 0.0 in the checks).

## Layout

```text
calibrate/
  audit/          NLL scoring, five-arm construction, decomposition
  compressors/    Activation Beacon adapter (Qwen2 remote code, Gate A checks, windows)
  stats/          canonical 10k paired bootstrap and summaries
  qformer/        Q-Former checkpoint audits and step curves (no training code)
scripts/          table builder, one-command CPU reproduction, cluster launch templates
results/
  tables/         compact table JSONs and aggregate summaries
  per_sample/     raw per-sample NLL / action records (22.4k rows across 74 files)
  reports/        experiment notes: protocol details and caveats per table
docs/             method, data, environment and reproduction notes
figures/          blog/paper figures (PDF + PNG) and their data sources
examples/         recompute Table 1 cells and the donor strata from the shipped rows (CPU, stdlib only)
tests/            CPU-only invariant and recomputation checks
```

## Quick start

```bash
# 0. optional: the self-check and the example need only the standard library
python -m pip install -e .                # importable `calibrate` package; ".[audit]" adds the GPU stack

# 1. from a git clone: run the tests, rebuild every table and compare bytes (~1 min, no GPU, no network)
bash scripts/reproduce.sh

# 2. recompute one Table 1 cell and compare it with the published numbers (~1 s)
python examples/decompose_one_cell.py     # --list shows the other cells; see examples/README.md

# 3. full audits need the upstream weights; point MOC_ROOT at your workspace
python -m pip install -e ".[audit]"           # minimum versions, as in requirements.txt
export MOC_ROOT=/path/to/workspace        # layout: docs/env.md
python calibrate/audit/audit_public_icae.py --help
```

All audit scripts and launch templates resolve paths under `MOC_ROOT` (default
`~/moc_workspace`). Weights come from their original Hugging Face projects; see
[`docs/data.md`](docs/data.md).

## Main results

Main cells, as `Delta_total / Delta_calib / Delta_content` (NLL, nats):

| compressor              | setting     | total  | calib  | content |
| ----------------------- | ----------- | ------ | ------ | ------- |
| AutoCompressor          | 2K / 128    | +0.767 | +0.535 | +0.232  |
| ICAE (pretrained)       | 2K / 512    | +0.559 | +0.480 | +0.078  |
| Q-Former                | 32K / 1K    | +0.455 | +0.453 | +0.002  |
| Activation Beacon (r=8) | 2K / 512    | +0.849 | +0.469 | +0.380  |

Most of the apparent gain for AutoCompressor, ICAE and the Q-Former is calibration,
not instance content. `scripts/reproduce.sh` recomputes these four cells from the
shipped per-sample records.

### Where the figures and tables come from

| Item                    | Table JSON                        | Per-sample source                                                                  |
| ----------------------- | --------------------------------- | ---------------------------------------------------------------------------------- |
| SWE main table          | `results/tables/t1_swe.json`      | `results/per_sample/public/`, `results/per_sample/qformer/`, `results/per_sample/beacon/` |
| Domain / raw tables     | `results/tables/t2_domain.json`   | `results/per_sample/domain_spectrum/`, `results/per_sample/raw_decomposition/`     |
| Retention / format bias | `results/tables/t3_retention.json`, `results/tables/beacon_retention_table.json` | `results/per_sample/raw_decomposition/`, `results/per_sample/qformer/retention/`, `results/per_sample/beacon/` |
| Action metrics          | `results/tables/t4_action.json`   | `results/per_sample/action_behavior/`                                                 |
| Q-Former step dynamics  | `results/tables/t6_step_curves.json` | `results/per_sample/qformer_step_curves/`                                        |
| Donor reach, token types | `results/tables/supplements/template_calib/summary.json` | aggregate only                                                   |
| Same/cross-repo donors  | computed by `examples/donor_strata.py` | `results/per_sample/public/`, `results/per_sample/qformer/donor_drift/`          |
| Q-Former repeated compression | `results/tables/supplements/qformer_drift/summary.json` | `results/per_sample/qformer/donor_drift/`                  |

`results/tables/table_manifest.json` records, for every table file, where it
appears in the write-up, what generates it, whether it is recomputed from
per-sample rows or assembled from audit summaries, and which inputs it reads.
[`figures/README.md`](figures/README.md) lists the data behind every figure.
`SHA256SUMS` covers all 270 files besides itself (`shasum -a 256 -c SHA256SUMS`).

## CPU-only checks

Everything in `tests/` and `scripts/reproduce.sh` is CPU-only:

```bash
python -m unittest discover -s tests -v    # 19 tests
python scripts/build_tables.py             # rebuild compact table JSONs
python scripts/audit_per_sample_identity.py
```

The tests cover the decomposition identity, bootstrap repeatability, the
`choose_partner` ring control, recomputation of the four main cells and of the
ICAE native-template intervals, and the example scripts (every cell of
`t1_swe.json` must resolve to its per-sample rows; the same/cross-repo split
must match the write-up).

## Weights and data

Compressor weights are downloaded from their original Hugging Face projects or
official releases; none are shipped here. SWE-bench, Compact-Bench, LoCoMo,
Alpaca+, CodeSearchNet, Hermes and GSM8K keep their own licenses. The
repository contains only derived window identifiers, construction scripts and
NLL/action outputs, not the raw source corpora.

## Citation

```bibtex
@misc{ren2026memoryorcalibration,
  title  = {Memory or Calibration? Auditing Whether Context Compressors Actually Encode Instance History},
  author = {Ren, Jialin and Lu, Yaxi and Gong, Kaisong and Liu, Yao and Lin, Yankai},
  year   = {2026}
}
```

## License

MIT. See [`LICENSE`](LICENSE). The LLaMA forward pass in `audit_public_gist.py`
is adapted from Hugging Face transformers and gisting and stays under
Apache-2.0 ([`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)). Upstream
checkpoints and datasets keep their own licenses; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

This repository accompanies the blog post ([English](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-42c5ee982aa9800eadd9c772c8d041c1) · [中文](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-4295ee982aa981bc8eeeff66c5c80b73)).
A paper is in preparation; when it appears, this README will link to it and the
repository will be updated to match.
