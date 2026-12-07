<div align="center">

# Memory or Calibration?

**Auditing whether context compressors actually encode each instance's history.**

[Blog (English)](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-42c5ee982aa9800eadd9c772c8d041c1) · [博客 (中文)](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-4295ee982aa981bc8eeeff66c5c80b73)

[![中文](https://img.shields.io/badge/README-%E4%B8%AD%E6%96%87-red.svg)](README-cn.md)

<img src="figures/fig1_decomposition.png" width="90%" alt="Target NLL under Recent, Mismatch and Gold memories for AutoCompressor and Gist">

<sub>Same target tokens, three memories. Recent→Mismatch is calibration (the gain you still get from another trajectory's memory); Mismatch→Gold is content (the extra gain that requires the sample's own memory).</sub>

</div>

## 📰 News

- 2026-12: blog post released ([English](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-42c5ee982aa9800eadd9c772c8d041c1) · [中文](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-4295ee982aa981bc8eeeff66c5c80b73)).

## 🔍 What we find

**Most of the NLL reduction doesn't come from the current sample's history.** Replace a sample's memory with another trajectory's, and our Q-Former still keeps 99.6% of its total NLL reduction—AutoCompressor keeps 69.8%, and pretrained ICAE keeps 78–86%. On unseen short instructions, the distortion flips sign: for Gist on Alpaca+, another instruction's memory raises NLL instead of lowering it, pulling total reduction (+0.605 nats) down to roughly half the content term (+1.246).

**A lower total NLL reduction can hide more content.** Pretrained and instruction-tuned ICAE share the same frozen Mistral decoder, so their no-memory baseline is identical. On SWE 2K/128, instruction tuning cuts total NLL reduction from +0.836 to +0.385 while lifting the content term from +0.175 to +0.335. If you rank checkpoints by the headline number, you throw away the one that remembers more.

**Smooth loss curves and stable rolling compression can reflect format alone.** Auditing our Q-Former every 50 steps shows own-memory NLL falling from 0.722 to 0.616, while another trajectory's memory tracks right alongside it from 0.720 to 0.621—92.9% of that 0.106 gain is calibration. Rolling the memory through 20 compression rounds barely moves it (cosine 0.991, NLL 0.616 → 0.640), simply because the first round never stored much instance content.

All three findings come from one change: compare each window against another in-domain sample's memory instead of no memory. That single extra forward pass splits total NLL reduction into a calibration term and a content term (see Method). Calibration isn't useless—it's a real domain prior. The issue is that total NLL reduction mixes it with instance content.

## 🧪 Method

We score each window under five conditions using the same frozen decoder:

- **Recent**: recent raw context only (no memory).
- **Gold**: the sample's own compressed history, followed by the recent context.
- **Mismatch**: another trajectory's compressed memory in place of the sample's own.
- **FullRawWindow**: uncompressed history plus recent context.
- **RawRecent / RawGold / RawMismatch**: the same three arms using raw text instead of compressed memory; these define the retention ratios.

The first three give the decomposition used throughout:

```text
Delta_total   = NLL(Recent)   - NLL(Gold)       apparent gain from adding memory
Delta_calib   = NLL(Recent)   - NLL(Mismatch)   gain an unrelated memory also gives
Delta_content = NLL(Mismatch) - NLL(Gold)       gain that needs the matched memory
```

By construction, `Delta_total = Delta_calib + Delta_content` holds exactly on every per-sample row (residual 0.0). To pick a donor, we scan forward in a ring to the next trajectory with a different group id, so no sample is ever paired with itself. Confidence intervals use 10k paired bootstrap resamples (seed 42); full protocol details are in [`docs/method.md`](docs/method.md).

## 📊 Results

Representative cells from the main table, reported as `Delta_total / Delta_calib / Delta_content` (NLL, in nats):

| compressor              | setting     | total  | calib  | content |
| ----------------------- | ----------- | ------ | ------ | ------- |
| AutoCompressor          | 2K / 128    | +0.767 | +0.535 | +0.232  |
| ICAE (pretrained)       | 2K / 512    | +0.559 | +0.480 | +0.078  |
| Q-Former                | 32K / 1K    | +0.455 | +0.453 | +0.002  |
| Activation Beacon (r=8) | 2K / 512    | +0.849 | +0.469 | +0.380  |

Calibration dominates the first three rows, while Activation Beacon puts 45% of its total into content. Across SWE settings, total NLL reduction for AutoCompressor and pretrained ICAE runs 3.3–7.2 times larger than the content term. Gist on Alpaca+ shows the opposite pattern (panel b of the top figure): negative calibration pulls total reduction (+0.605) below the content term (+1.246).

`scripts/reproduce.sh` recomputes all four cells directly from the per-sample files. Don't compare absolute NLLs across compressors—their tokenizers, base models, and window lengths differ. Compare the decomposition instead.

<div align="center">

<img src="figures/fig2_swe.png" width="70%" alt="Decomposition for all 13 SWE cells with a positive total gain">

<sub>All 13 SWE cells with a positive total NLL reduction. Instruction-tuned ICAE at H=4K is omitted because its total is negative.</sub>

</div>

## 🚀 Quick start

```bash
python -m pip install -e .                 # standard library only
bash scripts/reproduce.sh                  # 19 tests, rebuild every table, byte-compare (~1 min, CPU)
python examples/decompose_one_cell.py      # recompute one Table 1 cell (--list shows the others)
```

To run full audits from scratch, you'll need the upstream weights: install `.[audit]`, set `MOC_ROOT` to a workspace matching [`docs/env.md`](docs/env.md), and run e.g. `python calibrate/audit/audit_public_icae.py --help`.

## 📦 Data and models

We don't ship any model weights—download the compressor checkpoints from their original Hugging Face repos. SWE-bench, Compact-Bench, LoCoMo, Alpaca+, CodeSearchNet, Hermes, and GSM8K remain under their own licenses. This repo includes only derived window IDs, construction scripts, and NLL/action outputs, not the raw source corpora. See [`docs/data.md`](docs/data.md) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

<details>
<summary>📁 Repository layout</summary>

```text
calibrate/
  audit/          NLL scoring, five-arm construction, decomposition
  compressors/    Activation Beacon adapter
  stats/          10k paired bootstrap and summaries
  qformer/        Q-Former checkpoint audits and step curves
scripts/          table builder, CPU reproduction, cluster launch templates
results/
  tables/         table JSONs and aggregate summaries
  per_sample/     per-sample NLL and action records (22.4k rows, 74 files)
  reports/        protocol notes per experiment
docs/             method, data, environment, reproduction
figures/          blog and paper figures, and their data sources
examples/         recompute Table 1 cells and donor strata (CPU, standard library)
tests/            CPU-only checks
```

</details>

## 📚 Citation

```bibtex
@misc{ren2026memoryorcalibration,
  title  = {Memory or Calibration? Auditing Whether Context Compressors Actually Encode Instance History},
  author = {Ren, Jialin and Lu, Yaxi and Gong, Kaisong and Liu, Yao and Lin, Yankai},
  year   = {2026}
}
```

## ⚖️ License

MIT. The LLaMA forward pass in `calibrate/audit/audit_public_gist.py` is adapted from Hugging Face transformers and gisting and stays under Apache-2.0 ([`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)). Upstream checkpoints and datasets keep their own licenses; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
