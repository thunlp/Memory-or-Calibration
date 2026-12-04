#!/usr/bin/env python3
"""Homologous SWE validation drift curve for the frozen Q-Former compressor.

Single-process by default (no NCCL). Under torchrun each rank takes a stride
of the validation split and writes its own JSONL; ``--merge-only`` pools them
after every rank has exited. The cache's test split is never scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

from behavior_eval import evaluate_behavior_generation, stop_token_ids
from audit_metrics import DEPTHS, MODE_DEPTHS, split_token_ids, summarize_drift_rows
from modeling import LatentCompressor
from scoring import _condition_nll_from_ids
from unit_data import TextUnitDataset

EXPECTED_CHECKPOINT_SHA = "9057e56106e41ea745443a508456b89b64475950983dbb91831f4aadd5e2cf29"
EXPECTED_CONFIG_SHA = "cf0f354ea809c596a6b6f55ac3b66b5896845f19282487e7ea3f9b7b989f6042"
EXPECTED_WEIGHT_SHA = "9e4e014547c59fb15737b9c328d65a6a0462113303361041f9758e26a5740fe9"
EXPECTED_TEMPLATE_SHA = "cc945752db555d60949b16989df4ccfeb52a313d6b4b5c5229dd786e2e9fcf1c"
EXPECTED_TOKENIZER_FP = "16818ab4115cc9eab50bbdad2bfc2eb731c522aabd119950b6350f7694994bf2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_assets(model_dir: Path, checkpoint: Path) -> dict[str, str]:
    files = {
        "config.json": (model_dir / "config.json", EXPECTED_CONFIG_SHA),
        "pytorch_model.bin": (model_dir / "pytorch_model.bin", EXPECTED_WEIGHT_SHA),
        "chat_template.jinja": (model_dir / "chat_template.jinja", EXPECTED_TEMPLATE_SHA),
        "step_000500.pt": (checkpoint, EXPECTED_CHECKPOINT_SHA),
    }
    measured = {}
    for label, (path, expected) in files.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256_file(path)
        if digest != expected:
            raise SystemExit(f"SHA256 mismatch for {path}: {digest} != {expected}")
        measured[label] = digest
    return measured


def tokenizer_fingerprint(tokenizer: Any) -> str:
    from unit_data import tokenizer_fingerprint as fingerprint

    return str(fingerprint(tokenizer))


def memory_geometry(
    current: torch.Tensor, previous: torch.Tensor | None, first: torch.Tensor
) -> dict[str, float | None]:
    current_flat = current.detach().float().reshape(-1)
    first_flat = first.detach().float().reshape(-1)

    def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
        return float(torch.nn.functional.cosine_similarity(left, right, dim=0))

    stats: dict[str, float | None] = {
        "l2": float(torch.linalg.vector_norm(current_flat)),
        "cos_m1": cosine(current_flat, first_flat),
        "l2_drift_m1": float(torch.linalg.vector_norm(current_flat - first_flat)),
        "cos_prev": None,
        "l2_drift_prev": None,
    }
    if previous is not None:
        previous_flat = previous.detach().float().reshape(-1)
        stats["cos_prev"] = cosine(current_flat, previous_flat)
        stats["l2_drift_prev"] = float(torch.linalg.vector_norm(current_flat - previous_flat))
    return stats


def compress_chain(
    *,
    compressor: torch.nn.Module,
    backbone: torch.nn.Module,
    old_ids: torch.Tensor,
    depths: tuple[int, ...],
) -> dict[str, dict[int, dict[str, Any]]]:
    """Mode A is the single-pass memory of the whole old history (depth 1, the
    Table 1 Gold memory). Mode B splits the old history into n token cuts and
    compresses them in turn, each step also reading the previous memory.

    Geometry is measured against the immediate predecessor and the first memory.
    """
    device = old_ids.device

    def encode(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if ids.shape[1] == 0:
            width = int(next(backbone.parameters()).shape[-1])
            evidence = torch.zeros(
                1, 0, width, device=device, dtype=next(backbone.parameters()).dtype
            )
            mask = torch.zeros(1, 0, dtype=torch.bool, device=device)
            return evidence, mask
        mask = torch.ones_like(ids, dtype=torch.bool)
        evidence = backbone(
            input_ids=ids,
            attention_mask=mask.long(),
            use_cache=False,
            return_dict=True,
        ).last_hidden_state
        return evidence, mask

    def step(
        evidence: torch.Tensor, mask: torch.Tensor, prev: torch.Tensor | None
    ) -> torch.Tensor:
        if prev is not None:
            prev = prev.to(device=evidence.device, dtype=evidence.dtype)
        # Training evaluates the fp32 compressor under bf16 autocast. A direct
        # call fails because backbone evidence is bf16 and the weights are fp32.
        amp = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if evidence.is_cuda
            else torch.autocast("cpu", enabled=False)
        )
        with amp:
            memory = compressor(evidence, mask, prev_memory=prev)
        return memory.to(dtype=evidence.dtype)

    def pack(
        memory: torch.Tensor, previous: torch.Tensor | None, first: torch.Tensor, realized: int
    ) -> dict[str, Any]:
        return {
            "memory": memory,
            "geometry": memory_geometry(memory, previous, first),
            "realized_steps": realized,
        }

    evidence, mask = encode(old_ids)
    first = step(evidence, mask, None)
    empty = evidence[:, :0, :]
    empty_mask = mask[:, :0]
    mode_a = {1: pack(first, None, first, 1)}

    mode_b: dict[int, dict[str, Any]] = {}
    flat = old_ids[0].detach().cpu().tolist()
    for depth in depths:
        previous_b = None
        first_b = None
        current = None
        realized_steps = 0
        last_prev = None
        for piece in split_token_ids(flat, depth):
            if not piece:
                continue
            piece_ids = torch.tensor(piece, dtype=torch.long, device=device).unsqueeze(0)
            piece_evidence, piece_mask = encode(piece_ids)
            current = step(piece_evidence, piece_mask, previous_b)
            realized_steps += 1
            if first_b is None:
                first_b = current
            last_prev = previous_b
            previous_b = current
        if current is None or first_b is None:
            current = step(empty, empty_mask, None)
            mode_b[depth] = pack(current, None, current, 1)
        else:
            mode_b[depth] = pack(current, last_prev, first_b, realized_steps)
    return {"MemoryA": mode_a, "MemoryB": mode_b}


def _behavior_public(result: dict[str, Any]) -> dict[str, Any]:
    metrics = result["metrics"]
    keep = (
        "tool_name_exact",
        "tool_call_validity",
        "argument_key_f1",
        "token_f1",
        "exact_match",
        "num_examples",
        "num_tool_examples",
    )
    return {
        "text": result["generated_text"][0],
        "metrics": {key: metrics.get(key) for key in keep},
    }


def score_context(
    *,
    model: torch.nn.Module,
    tokenizer: Any,
    context_ids: torch.Tensor | None,
    context_mask: torch.Tensor | None,
    prefix_embeds: torch.Tensor | None,
    prefix_mask: torch.Tensor | None,
    target_ids: torch.Tensor,
    target_mask: torch.Tensor,
    generate: bool,
) -> dict[str, Any]:
    if context_ids is not None and context_mask is not None:
        nll, _logits = _condition_nll_from_ids(
            model=model,
            context_ids=context_ids,
            context_mask=context_mask,
            target_ids=target_ids,
            target_mask=target_mask,
        )
        embeds = model.get_input_embeddings()(context_ids)
        mask = context_mask.long()
    else:
        assert prefix_embeds is not None and prefix_mask is not None
        target_embeds = model.get_input_embeddings()(target_ids)
        inputs = torch.cat((prefix_embeds, target_embeds), dim=1)
        attention = torch.cat((prefix_mask.long(), target_mask.long()), dim=1)
        logits = model(
            inputs_embeds=inputs,
            attention_mask=attention,
            use_cache=False,
            return_dict=True,
            logits_to_keep=target_ids.shape[1] + 1,
        ).logits[:, :-1]
        from scoring import masked_ce

        nll = masked_ce(logits, target_ids, target_mask)
        embeds = prefix_embeds
        mask = prefix_mask.long()
    payload: dict[str, Any] = {"nll": float(nll.detach())}
    if generate:
        generated = evaluate_behavior_generation(
            model,
            tokenizer,
            embeds,
            mask,
            reference_ids=target_ids,
            max_new_tokens=256,
            eos_id=stop_token_ids(tokenizer),
            pad_id=tokenizer.pad_token_id,
            use_cache=True,
        )
        public = _behavior_public(generated)
        payload["behavior"] = public["metrics"]
        payload["generated_text"] = public["text"]
    return payload


def memory_prefix(
    model: torch.nn.Module,
    memory: torch.Tensor,
    recent_ids: torch.Tensor,
    recent_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    recent_embeds = model.get_input_embeddings()(recent_ids)
    memory = memory.to(dtype=recent_embeds.dtype)
    embeds = torch.cat((memory, recent_embeds), dim=1)
    mask = torch.cat(
        (
            torch.ones(memory.shape[:2], dtype=torch.long, device=memory.device),
            recent_mask.long(),
        ),
        dim=1,
    )
    return embeds, mask


def choose_partner(index: int, identities: list[str]) -> int | None:
    width = len(identities)
    if width < 2:
        return None
    for shift in range(1, width):
        partner = (index + shift) % width
        if identities[partner] != identities[index]:
            return partner
    return (index + 1) % width


def load_rows(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def merge_outputs(output_dir: Path) -> dict[str, Any]:
    rows = load_rows(sorted(output_dir.glob("samples*.jsonl")))
    # A resumed rank appends; the last record for a sample wins.
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        by_id[str(row["sample_id"])] = row
    ordered = [by_id[key] for key in sorted(by_id)]
    summary = summarize_drift_rows(ordered)
    pooled = output_dir / "samples.jsonl"
    with pooled.open("w", encoding="utf-8") as handle:
        for row in ordered:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="val", choices=("val",))
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--no-generate", action="store_true")
    parser.add_argument("--merge-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        summary = merge_outputs(output_dir)
        print(json.dumps({"merged": summary["n_samples"], "guard": summary["readout_guard"]}, ensure_ascii=False))
        return

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if torch.cuda.is_available():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if rank == 0:
        measured = verify_frozen_assets(Path(args.model_path), Path(args.checkpoint))
        (output_dir / "sha256.json").write_text(
            json.dumps(measured, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    else:
        # Peers still re-hash before trusting the weights. The files are local.
        verify_frozen_assets(Path(args.model_path), Path(args.checkpoint))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    from unit_data import attach_external_chat_template

    attach_external_chat_template(tokenizer, args.model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    fingerprint = tokenizer_fingerprint(tokenizer)
    if fingerprint != EXPECTED_TOKENIZER_FP:
        raise SystemExit(f"tokenizer fingerprint {fingerprint} != {EXPECTED_TOKENIZER_FP}")

    dataset = TextUnitDataset(args.cache, args.split)
    stored_fp = str(dataset.fingerprint.get("tokenizer_fingerprint"))
    if stored_fp != EXPECTED_TOKENIZER_FP:
        raise SystemExit(f"cache tokenizer fingerprint {stored_fp} != {EXPECTED_TOKENIZER_FP}")

    indices = list(range(len(dataset)))
    if args.max_samples > 0:
        indices = indices[: args.max_samples]
    indices = indices[rank::world]
    identities = [str(dataset[index].get("instance_id")) for index in indices]

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        use_safetensors=False,
    ).to(device).eval()
    backbone = model.model
    hidden = int(model.config.hidden_size)
    compressor = LatentCompressor(
        hidden_size=hidden,
        memory_tokens=256,
        layers=1,
        heads=8,
        ffn_multiplier=2,
        adapter_multiplier=2,
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    compressor.load_state_dict(checkpoint["compressor"])
    compressor.eval()
    parameter_count = sum(parameter.numel() for parameter in compressor.parameters())
    if parameter_count != 67678208 or len(checkpoint["compressor"]) != 25:
        raise SystemExit(
            f"checkpoint shape {len(checkpoint['compressor'])} keys / {parameter_count} params"
        )

    if rank == 0:
        config = {
            "model_path": args.model_path,
            "checkpoint": args.checkpoint,
            "cache": args.cache,
            "split": args.split,
            "depths": list(DEPTHS),
            "generate": not args.no_generate,
            "world_size": world,
            "tokenizer_fingerprint": fingerprint,
            "checkpoint_step": checkpoint.get("step"),
            "trainable_parameters": parameter_count,
            "note": (
                "Reload path only. The in-run 0.601757 number from the 8-rank "
                "training log is not a baseline for this file."
            ),
        }
        (output_dir / "run_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    jsonl_path = output_dir / (f"samples.rank{rank}.jsonl" if world > 1 else "samples.jsonl")
    done = {
        str(row["sample_id"])
        for row in load_rows([jsonl_path])
    }
    generate = not args.no_generate

    memories: list[torch.Tensor | None] = [None] * len(indices)
    prepared: dict[int, tuple[int, dict[str, Any], dict[str, Any]]] = {}
    with torch.no_grad():
        for local_index, sample_index in enumerate(indices):
            sample = dataset[sample_index]
            old_ids = sample["old_ids"].to(device).unsqueeze(0)
            chains = compress_chain(
                compressor=compressor,
                backbone=backbone,
                old_ids=old_ids,
                depths=DEPTHS,
            )
            memories[local_index] = chains["MemoryA"][1]["memory"].detach().to("cpu")
            if str(sample["sample_id"]) not in done:
                prepared[local_index] = (sample_index, sample, chains)

        for local_index, (sample_index, sample, chains) in sorted(prepared.items()):
            recent_ids = sample["recent_ids"].to(device).unsqueeze(0)
            recent_mask = torch.ones_like(recent_ids, dtype=torch.bool)
            target_ids = sample["target_ids"].to(device).unsqueeze(0)
            target_mask = torch.ones_like(target_ids, dtype=torch.bool)
            full_ids = sample["full_raw_ids"].to(device).unsqueeze(0)
            full_mask = torch.ones_like(full_ids, dtype=torch.bool)
            budget_ids = sample["budget_token_recent_ids"].to(device).unsqueeze(0)
            budget_mask = torch.ones_like(budget_ids, dtype=torch.bool)
            partner = choose_partner(local_index, identities)
            conditions: dict[str, Any] = {
                "FullRawWindow": score_context(
                    model=model,
                    tokenizer=tokenizer,
                    context_ids=full_ids,
                    context_mask=full_mask,
                    prefix_embeds=None,
                    prefix_mask=None,
                    target_ids=target_ids,
                    target_mask=target_mask,
                    generate=generate,
                ),
                "RecentOnly": score_context(
                    model=model,
                    tokenizer=tokenizer,
                    context_ids=recent_ids,
                    context_mask=recent_mask,
                    prefix_embeds=None,
                    prefix_mask=None,
                    target_ids=target_ids,
                    target_mask=target_mask,
                    generate=generate,
                ),
                "BudgetTokenRecent": score_context(
                    model=model,
                    tokenizer=tokenizer,
                    context_ids=budget_ids,
                    context_mask=budget_mask,
                    prefix_embeds=None,
                    prefix_mask=None,
                    target_ids=target_ids,
                    target_mask=target_mask,
                    generate=generate,
                ),
            }
            if partner is None or memories[partner] is None:
                conditions["MismatchMemory"] = {"nll": None, "mismatch_valid": False}
            else:
                embeds, mask = memory_prefix(
                    model, memories[partner].to(device), recent_ids, recent_mask
                )
                scored = score_context(
                    model=model,
                    tokenizer=tokenizer,
                    context_ids=None,
                    context_mask=None,
                    prefix_embeds=embeds,
                    prefix_mask=mask,
                    target_ids=target_ids,
                    target_mask=target_mask,
                    generate=generate,
                )
                scored["mismatch_partner_sample"] = str(dataset[indices[partner]]["sample_id"])
                scored["mismatch_valid"] = identities[partner] != identities[local_index]
                conditions["MismatchMemory"] = scored

            for mode, chain in chains.items():
                packed = {}
                for depth in MODE_DEPTHS[mode]:
                    state = chain[depth]
                    memory = state["memory"]
                    embeds, mask = memory_prefix(model, memory.to(device), recent_ids, recent_mask)
                    scored = score_context(
                        model=model,
                        tokenizer=tokenizer,
                        context_ids=None,
                        context_mask=None,
                        prefix_embeds=embeds,
                        prefix_mask=mask,
                        target_ids=target_ids,
                        target_mask=target_mask,
                        generate=generate,
                    )
                    scored.update(state["geometry"])
                    scored["depth"] = depth
                    scored["realized_steps"] = state["realized_steps"]
                    packed[str(depth)] = scored
                conditions[mode] = packed

            record = {
                "sample_id": sample["sample_id"],
                "instance_id": sample.get("instance_id"),
                "trajectory": sample.get("trajectory"),
                "old_token_count": int(sample.get("old_token_count") or sample["old_ids"].numel()),
                "recent_token_count": int(sample.get("recent_token_count") or sample["recent_ids"].numel()),
                "target_token_count": int(sample.get("target_token_count") or sample["target_ids"].numel()),
                "conditions": conditions,
            }
            with jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            print(
                json.dumps(
                    {
                        "rank": rank,
                        "sample_id": record["sample_id"],
                        "memory_a_nll": conditions["MemoryA"]["1"]["nll"],
                        "full_nll": conditions["FullRawWindow"]["nll"],
                        "recent_nll": conditions["RecentOnly"]["nll"],
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            del sample, chains
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if world == 1:
        summary = merge_outputs(output_dir)
        print(json.dumps({"guard": summary["readout_guard"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
