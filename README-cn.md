<div align="center">

# Memory or Calibration?

**上下文压缩器到底有没有记住当前样本的历史？**

[博客 (中文)](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-4295ee982aa981bc8eeeff66c5c80b73) · [Blog (English)](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-42c5ee982aa9800eadd9c772c8d041c1)

[![English](https://img.shields.io/badge/README-English-blue.svg)](README.md)

<img src="figures/fig1_decomposition.png" width="90%" alt="AutoCompressor 与 Gist 在 Recent、Mismatch、Gold 三种记忆下的目标 NLL">

<sub>同一批目标 token，三种条件。Recent 到 Mismatch 的差是校准项：换成另一条轨迹的 memory 也能拿到；Mismatch 到 Gold 的差是内容项：只有接上当前轨迹自己的 memory 才能多拿到的部分。</sub>

</div>

## 📰 动态

- 2026-12：博客发布（[中文](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-4295ee982aa981bc8eeeff66c5c80b73) · [English](https://renjialin.notion.site/Memory-or-Calibration-Auditing-Whether-Context-Compressors-Actually-Encode-Instance-History-42c5ee982aa9800eadd9c772c8d041c1)）。

## 🔍 主要发现

**大部分 NLL 降幅并不依赖当前样本的历史。** 把样本的 memory 换成另一条轨迹的，自训 Q-Former 仍能拿到 99.6% 的总降幅，AutoCompressor 拿到 69.8%，ICAE 预训练版拿到 78%–86%。在未见过的短指令上偏差走向反方向：Gist 在 Alpaca+ 上接另一条指令的 memory 反而会推高 NLL，导致总降幅（+0.605）只有内容项（+1.246）的一半左右。

**总降幅更低的版本，内容可能记得更多。** ICAE 预训练版和指令版共用同一个冻结的 Mistral 基座，不接 memory 时的基准完全一致。在 SWE 2K/128 上，指令微调把总降幅从 +0.836 降到了 +0.385，内容项却从 +0.175 升到了 +0.335。如果只按总降幅挑模型，就会把记住更多内容的版本淘汰掉。

**训练曲线平滑、多轮压缩稳定，也可能只学到了通用格式。** 对自训 Q-Former 每 50 步做一次审计：接自己 memory 的 NLL 从 0.722 降到 0.616，但接另一条轨迹 memory 的曲线几乎平行地从 0.720 降到 0.621——0.106 的总改善里，92.9% 都是校准项。把 memory 连续压缩 20 轮，余弦相似度仍有 0.991，NLL 也只从 0.616 挪到 0.640，原因很简单：第一轮原本就没编码多少样本内容。

这三条发现都来自同一个改动：把默认对照从“不接 memory”换成“接另一条同类样本的 memory”。只需多算一次前向，总降幅就能拆成校准项和内容项（见“方法”）。校准本身是有用的领域先验，并非噪声；问题在于只看总降幅会把两者混在一起。

## 🧪 方法

每个窗口都在同一个冻结解码器下计算五种条件：

- **Recent**：只给最近的原始上下文（不接 memory）。
- **Gold**：给当前轨迹自己压缩得到的 memory，再接最近上下文。
- **Mismatch**：把 memory 换成另一条轨迹的。
- **FullRawWindow**：不做压缩，直接给完整原文历史和最近上下文。
- **RawRecent / RawGold / RawMismatch**：同样的三种对照条件，但把 memory 换成未压缩的原文，用来计算保留率。

前三种条件给出全文使用的分解：

```text
Delta_total   = NLL(Recent)   - NLL(Gold)       加上记忆后表面下降了多少
Delta_calib   = NLL(Recent)   - NLL(Mismatch)   换成别人的记忆也能拿到的部分
Delta_content = NLL(Mismatch) - NLL(Gold)       只有配上自己的记忆才拿到的部分
```

每条样本都严格满足 `Delta_total = Delta_calib + Delta_content`（残差为 0.0）。对照样本按 group id 向后环形扫描，取第一条来自不同轨迹的样本，保证不会配到自己。置信区间由 10k 次配对 bootstrap 计算（种子 42），完整协议见 [`docs/method.md`](docs/method.md)。

## 📊 结果

主表代表格点（`Delta_total / Delta_calib / Delta_content`，单位：nat）：

| 压缩器                  | 设置      | 总降幅 | 校准项 | 内容项 |
| ----------------------- | --------- | ------ | ------ | ------ |
| AutoCompressor          | 2K / 128  | +0.767 | +0.535 | +0.232 |
| ICAE（预训练）          | 2K / 512  | +0.559 | +0.480 | +0.078 |
| Q-Former                | 32K / 1K  | +0.455 | +0.453 | +0.002 |
| Activation Beacon (r=8) | 2K / 512  | +0.849 | +0.469 | +0.380 |

前三行里校准项都占主导；Activation Beacon 是例外，内容项占到总降幅的 45%。在 SWE 各项设置上，AutoCompressor 和 ICAE 预训练版的总降幅是内容项的 3.3–7.2 倍。相反的情况出现在 Alpaca+ 上的 Gist（见顶部图 b）：校准项为负，导致总降幅（+0.605）反而小于内容项（+1.246）。

运行 `scripts/reproduce.sh` 会直接从逐样本记录重算这四个格点。不同压缩器的分词器、基座模型和窗口长度都不相同，绝对 NLL 不能直接横向比较，可以比较的是这里的拆分比例。

<div align="center">

<img src="figures/fig2_swe.png" width="70%" alt="13 个总降幅为正的 SWE 格点的分解">

<sub>全部 13 个总降幅为正的 SWE 格点。ICAE 指令版在 H=4K 下总降幅为负，未列入图中。</sub>

</div>

## 🚀 快速开始

```bash
python -m pip install -e .                 # 只用标准库
bash scripts/reproduce.sh                  # 19 个测试，重建全部表并逐字节比对（约 1 分钟，纯 CPU）
python examples/decompose_one_cell.py      # 重算一个主表格点（--list 查看其他格点）
```

如需从头重跑完整审计，请先准备上游权重：安装 `.[audit]`，按 [`docs/env.md`](docs/env.md) 的目录结构设置 `MOC_ROOT`，再运行对应脚本（例如 `python calibrate/audit/audit_public_icae.py --help`）。

## 📦 数据与模型

本仓库不附带任何模型权重，各压缩器 checkpoint 请从对应的 Hugging Face 项目下载。SWE-bench、Compact-Bench、LoCoMo、Alpaca+、CodeSearchNet、Hermes 与 GSM8K 均保留各自原有许可证。仓库内仅包含派生的窗口 ID、构造脚本以及 NLL / 动作评测输出，不含原始语料；详见 [`docs/data.md`](docs/data.md) 与 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

<details>
<summary>📁 目录结构</summary>

```text
calibrate/
  audit/          NLL 打分、五组条件与分解
  compressors/    Activation Beacon 适配
  stats/          10k 次配对 bootstrap 与汇总
  qformer/        Q-Former 各 checkpoint 的审计与步数曲线
scripts/          重建表、CPU 复现、集群启动模板
results/
  tables/         表格 JSON 与汇总
  per_sample/     逐样本 NLL / 动作记录（2.24 万行，74 个文件）
  reports/        各实验的协议说明
docs/             方法、数据、环境、复现
figures/          博客与论文用图及其数据来源
examples/         重算主表格点与同仓库分层（CPU，只用标准库）
tests/            CPU 自检
```

</details>

## 📚 引用

```bibtex
@misc{ren2026memoryorcalibration,
  title  = {Memory or Calibration? Auditing Whether Context Compressors Actually Encode Instance History},
  author = {Ren, Jialin and Lu, Yaxi and Gong, Kaisong and Liu, Yao and Lin, Yankai},
  year   = {2026}
}
```

## ⚖️ 许可

MIT。`calibrate/audit/audit_public_gist.py` 里的 LLaMA 前向代码改编自 Hugging Face transformers 与 gisting，仍按 Apache-2.0 发布（[`LICENSES/Apache-2.0.txt`](LICENSES/Apache-2.0.txt)）。上游模型与数据保留各自许可证，见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
