#!/usr/bin/env python3
"""Pure-inference drift audit of a series of existing Q-Former checkpoints.

This is the Step-1A path of the Q-Former collapse task: reuse the checkpoints
already written by training, reload them, and score the fixed 256-window SWE
validation set with the drift donor.  It performs no training and no mutation
of the source checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
# Scoring, drift and data modules live in calibrate/audit/ of this repository.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audit"))

from audit_retention_and_qformer_raw import org_key  # noqa: E402
from qformer_drift_eval import score_context  # noqa: E402
from audit_metrics import summarize_drift_rows  # noqa: E402
from modeling import LatentCompressor  # noqa: E402
from unit_data import TextUnitDataset  # noqa: E402


def compress(compressor, backbone, old_ids):
    mask = torch.ones_like(old_ids, dtype=torch.bool)
    evidence = backbone(
        input_ids=old_ids, attention_mask=mask.long(), use_cache=False, return_dict=True
    ).last_hidden_state
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if evidence.is_cuda else torch.autocast("cpu", enabled=False)
    with amp:
        memory = compressor(evidence, mask, prev_memory=None)
    return memory.to(dtype=evidence.dtype)


def prefix(model, memory, recent_ids, recent_mask):
    recent_embeds = model.get_input_embeddings()(recent_ids)
    memory = memory.to(dtype=recent_embeds.dtype)
    embeds = torch.cat((memory, recent_embeds), dim=1)
    mask = torch.cat(
        (torch.ones(memory.shape[:2], dtype=torch.long, device=memory.device), recent_mask.long()), dim=1
    )
    return embeds, mask


DEFAULT_MODEL = (
    f"{MOC_ROOT}/omni-agent-memory/models/"
    "MiniCPM5-2.6B-step50-hf.chat_template_v1.2.0"
)
DEFAULT_CACHE = (
    f"{MOC_ROOT}/omni-agent-memory/outputs/"
    "phase1_v2eval11_shared_v4_32k/samples_v4.pt"
)
DEFAULT_DRIFT = (
    f"{MOC_ROOT}/omni-agent-memory/outputs/"
    "qformer_drift/donor_drift/samples.jsonl"
)
# Fixed-arm reference (RecentOnly / FullRawWindow per sample), shipped with
# this repository.
DEFAULT_BASELINE = (
    Path(__file__).resolve().parents[2]
    / "results/per_sample/qformer_step_curves/retrain_endpoints/s42/per_sample.jsonl"
)
BOOT = 10_000
SEED = 42


def _bootstrap(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "ci95": None}
    rng = random.Random(SEED)
    n = len(values)
    draws = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOT)
    )
    return {
        "n": n,
        "mean": sum(values) / n,
        "ci95": [draws[int(0.025 * (BOOT - 1))], draws[int(0.975 * (BOOT - 1))]],
    }


def _cluster_bootstrap(by_cluster: dict[str, list[float]]) -> dict:
    clusters = sorted(by_cluster)
    rng = random.Random(SEED)
    draws = []
    for _ in range(BOOT):
        picked = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        vals = [v for cluster in picked for v in by_cluster[cluster]]
        draws.append(sum(vals) / len(vals))
    draws.sort()
    flat = [v for cluster in clusters for v in by_cluster[cluster]]
    return {
        "n": len(flat),
        "n_clusters": len(clusters),
        "mean": sum(flat) / len(flat),
        "ci95": [draws[int(0.025 * (BOOT - 1))], draws[int(0.975 * (BOOT - 1))]],
    }


def _summarize(rows: list[dict]) -> dict:
    gold = [float(row["conditions"]["GoldMemory"]["nll"]) for row in rows]
    mismatch = [float(row["conditions"]["MismatchMemory"]["nll"]) for row in rows]
    recent = [float(row["conditions"]["RecentOnly"]["nll"]) for row in rows]
    full = [float(row["conditions"]["FullRawWindow"]["nll"]) for row in rows]
    values = {
        "delta_total": [a - b for a, b in zip(recent, gold)],
        "delta_calib": [a - b for a, b in zip(recent, mismatch)],
        "delta_content": [a - b for a, b in zip(mismatch, gold)],
    }
    by_cluster = {key: {} for key in values}
    for row, delta_total, delta_calib, delta_content in zip(
        rows,
        values["delta_total"],
        values["delta_calib"],
        values["delta_content"],
    ):
        cluster = str(row["instance_id"])
        for key, value in (
            ("delta_total", delta_total),
            ("delta_calib", delta_calib),
            ("delta_content", delta_content),
        ):
            by_cluster[key].setdefault(cluster, []).append(float(value))
    return {
        "n": len(rows),
        "nll": {
            "Recent": sum(recent) / len(recent),
            "FullRawWindow": sum(full) / len(full),
            "Gold": sum(gold) / len(gold),
            "Mismatch": sum(mismatch) / len(mismatch),
        },
        "delta_total": {
            "iid": _bootstrap(values["delta_total"]),
            "cluster": _cluster_bootstrap(by_cluster["delta_total"]),
        },
        "delta_calib": {
            "iid": _bootstrap(values["delta_calib"]),
            "cluster": _cluster_bootstrap(by_cluster["delta_calib"]),
        },
        "delta_content": {
            "iid": _bootstrap(values["delta_content"]),
            "cluster": _cluster_bootstrap(by_cluster["delta_content"]),
        },
    }


def _mean_pairwise_cosine(vectors: list[torch.Tensor]) -> float:
    if len(vectors) < 2:
        return float("nan")
    matrix = torch.stack([v.float().flatten() for v in vectors])
    matrix = F.normalize(matrix, dim=1)
    gram = matrix @ matrix.T
    n = gram.size(0)
    return float((gram.sum() - gram.diag().sum()) / (n * (n - 1)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", required=True)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model-path", default=DEFAULT_MODEL)
    parser.add_argument("--cache", default=DEFAULT_CACHE)
    parser.add_argument("--drift-samples", default=DEFAULT_DRIFT)
    parser.add_argument("--baseline-samples", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--memory-tokens", type=int, default=256)
    parser.add_argument(
        "--steps",
        default="50,100,150,200,250,300,350,400,450,500",
        help="comma-separated optimizer steps",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from unit_data import attach_external_chat_template

    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    attach_external_chat_template(tokenizer, args.model_path)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            use_safetensors=False,
        )
        .to(device)
        .eval()
    )
    backbone = model.model
    dataset = TextUnitDataset(args.cache, "val")
    if len(dataset) != 256:
        raise AssertionError(f"expected 256 validation windows, got {len(dataset)}")

    drift: dict[str, str] = {}
    for line in Path(args.drift_samples).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        partner = row.get("conditions", {}).get("MismatchMemory", {}).get(
            "mismatch_partner_sample"
        )
        if partner:
            drift[str(row["sample_id"])] = str(partner)
    index_of = {str(dataset[i]["sample_id"]): i for i in range(len(dataset))}
    samples = [dataset[i] for i in range(len(dataset))]
    donor_index = []
    for sample in samples:
        partner = index_of.get(drift.get(str(sample["sample_id"]), ""))
        if partner is None:
            raise AssertionError(f"missing drift donor for {sample['sample_id']}")
        donor_index.append(partner)
    instance_ids = [str(sample["instance_id"]) for sample in samples]
    donor_instance_ids = [instance_ids[p] for p in donor_index]
    n_same = sum(org_key(a) == org_key(b) for a, b in zip(instance_ids, donor_instance_ids))
    n_cross = len(samples) - n_same
    if (n_cross, n_same) != (180, 76):
        raise AssertionError(f"expected 180/76 strata, got {n_cross}/{n_same}")

    baseline = {}
    for line in args.baseline_samples.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            baseline[str(row["sample_id"])] = row
    if set(baseline) != set(index_of):
        raise AssertionError("baseline and validation sample IDs differ")

    # These are checkpoint-independent.  Compute once and assert against the canonical audit.
    fixed = {}
    started = time.time()
    for i, sample in enumerate(samples):
        recent = sample["recent_ids"].to(device).unsqueeze(0)
        target = sample["target_ids"].to(device).unsqueeze(0)
        full = sample["full_raw_ids"].to(device).unsqueeze(0)
        with torch.inference_mode():
            recent_nll = score_context(
                model=model,
                tokenizer=tokenizer,
                context_ids=recent,
                context_mask=torch.ones_like(recent, dtype=torch.bool),
                prefix_embeds=None,
                prefix_mask=None,
                target_ids=target,
                target_mask=torch.ones_like(target, dtype=torch.bool),
                generate=False,
            )
            full_nll = score_context(
                model=model,
                tokenizer=tokenizer,
                context_ids=full,
                context_mask=torch.ones_like(full, dtype=torch.bool),
                prefix_embeds=None,
                prefix_mask=None,
                target_ids=target,
                target_mask=torch.ones_like(target, dtype=torch.bool),
                generate=False,
            )
        fixed[str(sample["sample_id"])] = {
            "RecentOnly": recent_nll,
            "FullRawWindow": full_nll,
        }
        if i % 32 == 0:
            print(
                json.dumps(
                    {
                        "event": "fixed_score",
                        "done": i + 1,
                        "n": len(samples),
                        "elapsed_s": round(time.time() - started, 1),
                    }
                ),
                flush=True,
            )
    max_recent = max(
        abs(float(fixed[sid]["RecentOnly"]["nll"])
            - float(baseline[sid]["conditions"]["RecentOnly"]["nll"]))
        for sid in fixed
    )
    max_full = max(
        abs(float(fixed[sid]["FullRawWindow"]["nll"])
            - float(baseline[sid]["conditions"]["FullRawWindow"]["nll"]))
        for sid in fixed
    )
    if max_recent >= 1e-6 or max_full >= 1e-6:
        raise AssertionError(
            f"fixed-arm mismatch: max Recent={max_recent}, max Full={max_full}"
        )

    curve = []
    for step in [int(s) for s in args.steps.split(",") if s]:
        checkpoint = args.checkpoint_dir / f"step_{step:06d}.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        compressor = LatentCompressor(
            hidden_size=int(model.config.hidden_size),
            memory_tokens=args.memory_tokens,
            layers=1,
            heads=8,
            ffn_multiplier=2,
            adapter_multiplier=2,
        ).to(device)
        payload = torch.load(checkpoint, map_location=device, weights_only=False)
        compressor.load_state_dict(payload["compressor"])
        compressor.eval()
        rows = []
        memory_means = []
        step_started = time.time()
        for i, (sample, partner_index) in enumerate(zip(samples, donor_index)):
            donor_sample = samples[partner_index]
            with torch.inference_mode():
                own = compress(
                    compressor, backbone, sample["old_ids"].to(device).unsqueeze(0)
                )
            length = min(
                int(sample["old_ids"].numel()),
                int(donor_sample["old_ids"].numel()),
            )
            with torch.inference_mode():
                donor = compress(
                    compressor,
                    backbone,
                    donor_sample["old_ids"][-length:].to(device).unsqueeze(0),
                )
            recent = sample["recent_ids"].to(device).unsqueeze(0)
            target = sample["target_ids"].to(device).unsqueeze(0)
            recent_mask = torch.ones_like(recent, dtype=torch.bool)
            target_mask = torch.ones_like(target, dtype=torch.bool)
            gold_embeds, gold_mask = prefix(model, own, recent, recent_mask)
            mis_embeds, mis_mask = prefix(model, donor, recent, recent_mask)
            with torch.inference_mode():
                gold_nll = score_context(
                    model=model,
                    tokenizer=tokenizer,
                    context_ids=None,
                    context_mask=None,
                    prefix_embeds=gold_embeds,
                    prefix_mask=gold_mask,
                    target_ids=target,
                    target_mask=target_mask,
                    generate=False,
                )
                mis_nll = score_context(
                    model=model,
                    tokenizer=tokenizer,
                    context_ids=None,
                    context_mask=None,
                    prefix_embeds=mis_embeds,
                    prefix_mask=mis_mask,
                    target_ids=target,
                    target_mask=target_mask,
                    generate=False,
                )
            sample_id = str(sample["sample_id"])
            rows.append(
                {
                    "sample_id": sample_id,
                    "instance_id": str(sample["instance_id"]),
                    "donor_sample_id": str(donor_sample["sample_id"]),
                    "conditions": {
                        "RecentOnly": fixed[sample_id]["RecentOnly"],
                        "FullRawWindow": fixed[sample_id]["FullRawWindow"],
                        "GoldMemory": gold_nll,
                        "MismatchMemory": mis_nll,
                    },
                }
            )
            memory_means.append(own.mean(dim=1).squeeze(0).detach().cpu())
            if i % 32 == 0:
                print(
                    json.dumps(
                        {
                            "event": "step_score",
                            "series": args.series,
                            "step": step,
                            "done": i + 1,
                            "n": len(samples),
                            "elapsed_s": round(time.time() - step_started, 1),
                        }
                    ),
                    flush=True,
                )
        summary = _summarize(rows)
        step_dir = args.output_dir / f"step_{step:06d}"
        step_dir.mkdir(parents=True, exist_ok=True)
        with (step_dir / "per_sample.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        cosine = _mean_pairwise_cosine(memory_means)
        summary.update(
            {
                "series": args.series,
                "step": step,
                "checkpoint": str(checkpoint),
                "n_cross": n_cross,
                "n_same": n_same,
                "memory_mean_pairwise_cosine_i_neq_j": cosine,
                "fixed_arm_max_abs_recent_diff": max_recent,
                "fixed_arm_max_abs_full_diff": max_full,
            }
        )
        (step_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n"
        )
        curve.append(summary)
        print(json.dumps({"event": "step_done", **summary}), flush=True)
        torch.cuda.empty_cache()

    (args.output_dir / "step_curve.json").write_text(
        json.dumps(curve, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
