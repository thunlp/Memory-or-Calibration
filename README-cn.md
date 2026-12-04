<div align="center">

# Memory or Calibration?

**上下文压缩器到底有没有用上每条样本自己的历史？我们对 AutoCompressor、ICAE、Gist、Activation Beacon 和一个 Q-Former 做了同一套 NLL 对比，并把代码、窗口索引和逐样本结果一并公开。**

[English](README.md) · [博客 (中文)](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-4295ee982aa981bc8eeeff66c5c80b73) · [Blog (English)](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-42c5ee982aa9800eadd9c772c8d041c1) · [方法](docs/method.md) · [复现](docs/reproduce.md) · [数据](docs/data.md)

</div>

- **问题**：压缩器带来的 NLL 下降，可能只是*校准*——换一条不相干轨迹的记忆，效果也差不多；也可能真来自*实例内容*——只有这条轨迹自己的记忆才管用。本仓库把这两种来源分开。
- **方法**：五组条件怎么设、收益怎么拆、bootstrap 怎么做，见 [`docs/method.md`](docs/method.md)，文末注明各部分对应的代码位置。
- **复现**：[`docs/reproduce.md`](docs/reproduce.md) —— CPU 自检与完整审计步骤。
- **数据**：[`docs/data.md`](docs/data.md) —— 窗口怎么切、字段是什么意思，以及上游权重和语料从哪来。
- **环境**：[`docs/env.md`](docs/env.md) —— 固定环境与 `MOC_ROOT` 路径布局。

## 核心分解

```text
Delta_total   = NLL(Recent) - NLL(Gold)       加上压缩内存后，NLL 表面下降了多少
Delta_calib   = NLL(Recent) - NLL(Mismatch)   换成别人的内存也能拿到的部分
Delta_content = NLL(Mismatch) - NLL(Gold)     只有配上这条样本自己的内存才拿到的部分
```

三者严格满足 `Delta_total = Delta_calib + Delta_content`；自检中恒等残差为 0.0。

## 目录

```text
calibrate/
  audit/          NLL 打分、五组条件与分解
  compressors/    Activation Beacon 适配（Qwen2 远程代码、Gate A 检查、窗口构造）
  stats/          10k 次配对 bootstrap 与汇总
  qformer/        Q-Former 各 checkpoint 的审计与步数曲线（不含训练代码）
scripts/          重建表、一键 CPU 复现、集群启动模板
results/
  tables/         论文表格 JSON 与汇总
  per_sample/     逐样本 NLL / 动作指标（2.24 万行，74 个文件）
  reports/        各实验的协议细节与注意事项（英文）
docs/             方法、数据、环境、复现说明
figures/          博客与论文用图（PDF、PNG）及其数据来源
examples/         用仓库里的逐样本数据重算主表格点和同仓库分层（CPU，只用标准库）
tests/            CPU 自检
```

## 快速开始

```bash
# 0. 可选：自检和示例只用标准库
python -m pip install -e .                # 安装可导入的 calibrate 包；加 ".[audit]" 会装上 GPU 依赖

# 1. 在 clone 出来的目录里跑测试、重建全部表并逐字节比对（约 1 分钟，不用 GPU，不用联网）
bash scripts/reproduce.sh

# 2. 重算一个主表格点，和已发布的数字对照（约 1 秒）
python examples/decompose_one_cell.py     # 加 --list 查看其他格点；说明见 examples/README.md

# 3. 完整审计要下载上游权重；用 MOC_ROOT 指向你的工作目录
python -m pip install -e ".[audit]"           # 最低版本要求，与 requirements.txt 相同
export MOC_ROOT=/path/to/workspace        # 目录布局见 docs/env.md
python calibrate/audit/audit_public_icae.py --help
```

所有审计脚本和启动模板都从 `MOC_ROOT` 下找路径（默认 `~/moc_workspace`）。
权重从各自的 Hugging Face 项目下载，见 [`docs/data.md`](docs/data.md)。

## 关键数字

主表里的几个格点，按 `Delta_total / Delta_calib / Delta_content` 列出（NLL，单位 nat）：

| 压缩器                  | 设置      | 总降幅 | 校准项 | 内容项 |
| ----------------------- | --------- | ------ | ------ | ------ |
| AutoCompressor          | 2K / 128  | +0.767 | +0.535 | +0.232  |
| ICAE（预训练）          | 2K / 512  | +0.559 | +0.480 | +0.078  |
| Q-Former                | 32K / 1K  | +0.455 | +0.453 | +0.002  |
| Activation Beacon (r=8) | 2K / 512  | +0.849 | +0.469 | +0.380  |

AutoCompressor、ICAE 和 Q-Former 的收益大部分来自校准，而不是实例内容。
`scripts/reproduce.sh` 会用仓库里的逐样本记录把这四个格点重算一遍。

### 博客与论文各图表的文件来源

| 内容             | 表 JSON                              | 逐样本来源                                                                     |
| ---------------- | ------------------------------------ | ------------------------------------------------------------------------------ |
| SWE 主表         | `results/tables/t1_swe.json`         | `results/per_sample/public/`、`results/per_sample/qformer/`、`results/per_sample/beacon/` |
| 领域与原文表     | `results/tables/t2_domain.json`      | `results/per_sample/domain_spectrum/`、`results/per_sample/raw_decomposition/` |
| 保持率与格式偏置 | `results/tables/t3_retention.json`、`results/tables/beacon_retention_table.json` | `results/per_sample/raw_decomposition/`、`results/per_sample/qformer/retention/`、`results/per_sample/beacon/` |
| 动作指标         | `results/tables/t4_action.json`      | `results/per_sample/action_behavior/`                                             |
| Q-Former 步数变化 | `results/tables/t6_step_curves.json` | `results/per_sample/qformer_step_curves/`                                     |
| 对照粒度与 token 类型 | `results/tables/supplements/template_calib/summary.json` | 仅汇总                                                    |
| 同仓库 / 跨仓库对照 | 由 `examples/donor_strata.py` 计算 | `results/per_sample/public/`、`results/per_sample/qformer/donor_drift/`          |
| Q-Former 多轮压缩 | `results/tables/supplements/qformer_drift/summary.json` | `results/per_sample/qformer/donor_drift/`                        |

`results/tables/table_manifest.json` 注明每个表文件对应文章里的哪张表、由哪个脚本生成、是从逐样本重算还是从审计汇总拼装，以及读了哪些输入。每张博客/论文图用了哪些数据文件，见 [`figures/README.md`](figures/README.md)。
`SHA256SUMS` 覆盖除自身外的全部 270 个文件（`shasum -a 256 -c SHA256SUMS`）。

## 无 GPU 自检

`tests/` 与 `scripts/reproduce.sh` 都只跑 CPU：

```bash
python -m unittest discover -s tests -v    # 19 个测试
python scripts/build_tables.py             # 重建表 JSON
python scripts/audit_per_sample_identity.py
```

测试覆盖分解恒等式、bootstrap 能否复现、`choose_partner` 的环形对照、四个主表格点与 ICAE 原生模板区间的重算，以及示例脚本（每个 `t1_swe.json` 格点都要能对上它的逐样本数据；同仓库 / 跨仓库分层要和文中一致）。

## 权重与数据

压缩器权重从原始 Hugging Face 项目或官方发布物获取，不随仓库分发。
SWE-bench、Compact-Bench、LoCoMo、Alpaca+、CodeSearchNet、Hermes、GSM8K
各按自己的许可证使用；仓库只发布派生窗口 ID、构造脚本和 NLL / 动作输出。

## 引用

```bibtex
@misc{ren2026memoryorcalibration,
  title  = {Memory or Calibration? Auditing Whether Context Compressors Actually Encode Instance History},
  author = {Ren, Jialin and Lu, Yaxi and Gong, Kaisong and Liu, Yao and Lin, Yankai},
  year   = {2026}
}
```

## 许可

MIT，见 [`LICENSE`](LICENSE)。`audit_public_gist.py` 里的 LLaMA 前向代码改编自 Hugging Face
transformers 与 gisting，仍按 Apache-2.0 发布（[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)）。
上游模型与数据保留各自许可证，清单见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

本仓库配合博客文章发布（[中文](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-4295ee982aa981bc8eeeff66c5c80b73) · [English](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-42c5ee982aa9800eadd9c772c8d041c1)）。
论文还在准备中，发布后会在这里补上链接，仓库也会同步到论文定稿。
