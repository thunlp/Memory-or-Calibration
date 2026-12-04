#!/usr/bin/env python3
"""Mismatch audit of ICAE (Ge et al., ICLR 2024), Mistral-7B continuation.

The compressor is the released multi-span ICAE, not a reimplementation of the
paper in the abstract. History is split exactly as
``icae-main/code/icae_v2/modeling_icae_multi_span.py``: 128 memory slots and
mean compression rate 4, so each segment is about 512 tokens. Text embeddings
come from the frozen Mistral embedding table. The 128 memory-token embeddings
come from ``memory_token_embed`` rows 0..127. That span is run through Mistral
with the checkpoint LoRA enabled, and the memory is the last-layer hidden
state at the memory positions.

Decoding follows the non-training branch of the same file: the LoRA adapter is
off, and the memory hidden states are fed as ``inputs_embeds``. Pretraining
sets ``add_special_token_for_lm`` to false, so the language-modeling prompt is
the memory span itself. This audit therefore scores

  FullContext      NLL(Y | H, R)
  RecentOnly       NLL(Y | R)
  GoldMemory       NLL(Y | M_i, R)
  MismatchMemory   NLL(Y | M_j, R)
  MeanMemory       NLL(Y | mean M, R)

with no Mistral ``[INST]`` wrapper and no AE/FT token. Those tokens belong to
the instruction-finetune template and are not applied to FullContext. The
checkpoint is the pretrained autoencoding/LM model. The instruction-finetuned
safetensors file is a different objective and is not scored here.

LoRA is r=512, alpha=32, dropout ignored in eval, targets q_proj and v_proj,
scaling alpha/r. The vendored PEFT 0.4 does not know Mistral, so the delta is
applied with that formula instead of importing PEFT. Transformers 4.46 has no
``use_flash_attention_2``; attention is SDPA.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from threading import Thread
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_public_autocompressor import (  # noqa: E402
    COMPACT_PATH,
    LOCOMO_PATH,
    LOCOMO_VAL_IDS,
    MINICPM_DIR,
    SWE_CACHE,
    choose_partner,
    decompose,
    dump_per_sample,
    geometry_for_windows,
    length_summary,
    load_compact_dev_text,
    load_locomo_validation,
    load_swe_val,
    make_swe_windows,
    mean_softprompt,
    round_robin_spans,
    sha256_file,
    target_logit_bounds,
    write_json,
)

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
BASE_DIR = Path(f"{MOC_ROOT}/compressors/Mistral-7B-Instruct-v0.2")
ICAE_DIR = Path(f"{MOC_ROOT}/compressors/icae")
CHECKPOINTS = {
    "pretrained": ICAE_DIR / "mistral_7b_pretrained_icae.safetensors",
    "ft": ICAE_DIR / "mistral_7b_ft_icae.safetensors",
}
MEM_SIZE = 128
MEAN_RATE = 4
LORA_R = 512
LORA_ALPHA = 32
SCALING = LORA_ALPHA / LORA_R
VOCAB = 32000
HIDDEN = 4096
MAX_POSITION = 32768
TARGET = 256


class LoraLinear(nn.Module):
    """Base linear plus (alpha/r) * B @ A, matching PEFT LoRA with bias none."""

    def __init__(self, base: nn.Linear, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float):
        super().__init__()
        rank = int(lora_a.size(0))
        if lora_a.dim() != 2 or int(lora_a.size(1)) != base.in_features:
            raise RuntimeError(f"lora_A {tuple(lora_a.shape)} does not match in_features {base.in_features}")
        if tuple(lora_b.shape) != (base.out_features, rank):
            raise RuntimeError(f"lora_B {tuple(lora_b.shape)} != {(base.out_features, rank)}")
        self.base = base
        self.lora_A = nn.Parameter(lora_a, requires_grad=False)
        self.lora_B = nn.Parameter(lora_b, requires_grad=False)
        self.scaling = float(scaling)
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.enabled:
            delta = x @ self.lora_A.t() @ self.lora_B.t()
            out = out + delta * self.scaling
        return out


def compute_num_segments(total_length: int, mem_size: int = MEM_SIZE, mean_rate: int = MEAN_RATE) -> int:
    if total_length <= 0:
        raise ValueError("empty history")
    return math.ceil(total_length / (mem_size * mean_rate))


def _replace(root: nn.Module, name: str, module: nn.Module) -> None:
    parent = root
    parts = name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], module)


def install_lora(model: nn.Module, state: dict[str, torch.Tensor]) -> int:
    targets = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and (name.endswith("q_proj") or name.endswith("v_proj")):
            targets.append((name, module))
    if len(targets) != 64:
        raise RuntimeError(f"expected 32 layers x q/v = 64 linears, found {len(targets)}")
    prefix = "icae.base_model.model."
    for name, module in targets:
        key_a = f"{prefix}{name}.lora_A.default.weight"
        key_b = f"{prefix}{name}.lora_B.default.weight"
        if key_a not in state or key_b not in state:
            raise RuntimeError(f"checkpoint is missing LoRA for {name}")
        if int(state[key_a].size(0)) != LORA_R:
            raise RuntimeError(f"{name} LoRA rank {int(state[key_a].size(0))} != {LORA_R}")
        _replace(model, name, LoraLinear(module, state[key_a], state[key_b], SCALING))
    wrapped = sum(isinstance(module, LoraLinear) for module in model.modules())
    if wrapped != 64:
        raise RuntimeError(f"installed {wrapped} LoRA layers")
    return wrapped


def set_lora(model: nn.Module, enabled: bool) -> None:
    for module in model.modules():
        if isinstance(module, LoraLinear):
            module.enabled = enabled


class ICAERuntime:
    def __init__(self, model: nn.Module, memory_embed: nn.Embedding, device: torch.device):
        self.model = model
        self.memory_embed = memory_embed
        self.device = device
        self.mem_size = MEM_SIZE
        self.mean_rate = MEAN_RATE

    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        if int(token_ids.max()) >= VOCAB or int(token_ids.min()) < 0:
            raise RuntimeError("token id outside the Mistral vocab; memory ids are not fed through embed_tokens")
        return self.model.model.embed_tokens(token_ids.to(self.device))

    def compress(self, history: torch.Tensor) -> torch.Tensor:
        """Return memory hidden states as [1, num_segments * 128, hidden]."""
        input_ids = history.view(1, -1)
        total = int(input_ids.size(1))
        num_segments = compute_num_segments(total)
        segment_length = math.ceil(total / num_segments)
        slots = self.memory_embed.weight[: self.mem_size]
        pieces = []
        set_lora(self.model, True)
        with torch.inference_mode():
            for index in range(num_segments):
                start = index * segment_length
                end = min(start + segment_length, total)
                text = self.embed(input_ids[:, start:end])
                mem = slots.to(dtype=text.dtype, device=text.device).unsqueeze(0)
                embeds = torch.cat([text, mem], dim=1)
                out = self.model(inputs_embeds=embeds, output_hidden_states=True, use_cache=False)
                hidden = out.hidden_states[-1][:, -self.mem_size :, :]
                if tuple(hidden.shape) != (1, self.mem_size, HIDDEN):
                    raise RuntimeError(f"segment memory shape {tuple(hidden.shape)}")
                pieces.append(hidden)
        memory = torch.cat(pieces, dim=1)
        expected = num_segments * self.mem_size
        if tuple(memory.shape) != (1, expected, HIDDEN):
            raise RuntimeError(f"memory shape {tuple(memory.shape)} != (1, {expected}, {HIDDEN})")
        return memory.to(device="cpu", dtype=torch.bfloat16)

    def nll(self, context: torch.Tensor, target: torch.Tensor, memory: torch.Tensor | None) -> float:
        if int(context.numel()) < 1 or int(target.numel()) < 1:
            raise ValueError("empty context or target")
        set_lora(self.model, False)
        with torch.inference_mode():
            pieces = []
            soft_len = 0
            if memory is not None:
                soft = memory.to(device=self.device, dtype=self.model.dtype)
                if soft.dim() != 3 or int(soft.size(0)) != 1 or int(soft.size(2)) != HIDDEN:
                    raise RuntimeError(f"memory layout {tuple(soft.shape)}")
                pieces.append(soft)
                soft_len = int(soft.size(1))
            ctx = self.embed(context.view(1, -1))
            tgt = self.embed(target.view(1, -1))
            pieces.extend((ctx, tgt))
            embeds = torch.cat(pieces, dim=1)
            total = soft_len + int(context.numel()) + int(target.numel())
            if total > MAX_POSITION or int(embeds.size(1)) != total:
                raise RuntimeError(f"eval length {total} / embed {int(embeds.size(1))}")
            logits = self.model(inputs_embeds=embeds, use_cache=False).logits
        # Memory tokens occupy the front of this sequence, unlike AutoCompressor,
        # whose returned logits are aligned to the text tokens only.
        context_len = soft_len + int(context.numel())
        start, end = target_logit_bounds(context_len, int(target.numel()))
        taken = logits[:, start:end, :]
        if int(taken.size(1)) != int(target.numel()):
            raise RuntimeError("target logit slice has the wrong length")
        loss = F.cross_entropy(
            taken.float().reshape(-1, taken.size(-1)),
            target.view(1, -1).to(self.device).reshape(-1),
            reduction="mean",
        )
        return float(loss.detach())


def load_runtime(checkpoint: Path) -> tuple[ICAERuntime, Any]:
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    config_path = BASE_DIR / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("vocab_size") != VOCAB or config.get("model_type") != "mistral":
        raise RuntimeError(f"refusing base {config.get('model_type')} vocab {config.get('vocab_size')}")
    if config.get("num_key_value_heads") != 8 or float(config.get("rms_norm_eps")) != 1e-5:
        raise RuntimeError("base is not Mistral-7B-Instruct-v0.2")
    tokenizer = AutoTokenizer.from_pretrained(BASE_DIR, use_fast=False, local_files_only=True)
    tokenizer.model_max_length = 10**9
    model = AutoModelForCausalLM.from_pretrained(
        BASE_DIR,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    state = load_file(str(checkpoint))
    if "memory_token_embed.weight" not in state:
        raise RuntimeError("checkpoint has no memory_token_embed.weight")
    weight = state["memory_token_embed.weight"]
    if tuple(weight.shape) != (MEM_SIZE + 3, HIDDEN):
        raise RuntimeError(f"memory embed {tuple(weight.shape)} != {(MEM_SIZE + 3, HIDDEN)}")
    install_lora(model, state)
    memory = nn.Embedding(MEM_SIZE + 3, HIDDEN)
    with torch.no_grad():
        memory.weight.copy_(weight.float())
    device = torch.device("cuda")
    model.to(device)
    memory.to(device)
    model.eval()
    memory.eval()
    return ICAERuntime(model, memory, device), tokenizer


def gpu_gate(runtime: ICAERuntime, checkpoint: Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    reference = load_file(str(checkpoint))["memory_token_embed.weight"].float()
    embed_gap = float((runtime.memory_embed.weight.detach().float().cpu() - reference).abs().max())
    if embed_gap != 0.0:
        raise RuntimeError(f"memory embedding was not loaded, max abs {embed_gap}")
    left = torch.randint(3, 1000, (512,), generator=torch.Generator().manual_seed(0))
    right = torch.randint(3, 1000, (512,), generator=torch.Generator().manual_seed(1))
    with_lora = runtime.compress(left)
    set_lora(runtime.model, False)
    # compress() turns LoRA back on. Compare by a direct disabled forward of the same span.
    set_lora(runtime.model, False)
    text = runtime.embed(left.view(1, -1))
    slots = runtime.memory_embed.weight[:MEM_SIZE].to(dtype=text.dtype, device=text.device).unsqueeze(0)
    with torch.inference_mode():
        bare = runtime.model(
            inputs_embeds=torch.cat([text, slots], dim=1),
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states[-1][:, -MEM_SIZE:, :]
    set_lora(runtime.model, True)
    gap = float((with_lora.float() - bare.float().cpu()).abs().max())
    if gap < 1e-3:
        raise RuntimeError(f"LoRA does not change the memory hidden state, max abs {gap}")
    other = runtime.compress(right)
    if tuple(with_lora.shape) != (1, MEM_SIZE, HIDDEN):
        raise RuntimeError(f"512-token memory shape {tuple(with_lora.shape)}")
    cosine = float(
        F.cosine_similarity(with_lora.float().reshape(-1), other.float().reshape(-1), dim=0)
    )
    recent = torch.randint(3, 1000, (32,))
    target = torch.randint(3, 1000, (16,))
    gold = runtime.nll(recent, target, with_lora)
    mismatch = runtime.nll(recent, target, other)
    recent_only = runtime.nll(recent, target, None)
    if not all(math.isfinite(value) for value in (gold, mismatch, recent_only)):
        raise RuntimeError(f"non-finite NLL gold={gold} mismatch={mismatch} recent={recent_only}")
    if abs(gold - mismatch) < 1e-6:
        raise RuntimeError("swapping memories did not change NLL")
    long = runtime.compress(torch.randint(3, 1000, (2048,)))
    if tuple(long.shape) != (1, 4 * MEM_SIZE, HIDDEN):
        raise RuntimeError(f"2048-token memory shape {tuple(long.shape)}")
    return {
        "memory_embed_max_abs": embed_gap,
        "lora_on_vs_off_max_abs": gap,
        "random_memory_cosine": cosine,
        "nll_gold": gold,
        "nll_mismatch": mismatch,
        "nll_recent": recent_only,
        "memory_512": list(with_lora.shape),
        "memory_2048": list(long.shape),
        "lora_layers": 64,
        "scaling": SCALING,
    }


def continuation_windows(docs: list[dict[str, Any]], history: int, recent: int, target: int, limit: int):
    need = history + recent + target
    pairs = round_robin_spans([(doc["sample_id"], doc["ids"]) for doc in docs], need, need, limit)
    windows = []
    for ordinal, (doc_id, span) in enumerate(pairs):
        windows.append(
            {
                "id": f"{doc_id}#h{history}#r{recent}#w{ordinal:04d}",
                "group_id": doc_id,
                "memory_key": f"{doc_id}#h{history}#r{recent}#w{ordinal:04d}",
                "h": span[:history].contiguous(),
                "r": span[history : history + recent].contiguous(),
                "y": span[history + recent :].contiguous(),
            }
        )
    return windows


def score(runtime: ICAERuntime, windows: list[dict[str, Any]], task: str, setting: str, out_dir: Path):
    mem_path = out_dir / f"memories_{task}_{setting}.pt"
    row_path = out_dir / f"rows_{task}_{setting}.jsonl"
    groups = [str(item["group_id"]) for item in windows]
    if len(set(groups)) < 2:
        raise RuntimeError(f"{task}/{setting} needs at least two documents")
    if mem_path.is_file():
        saved = torch.load(mem_path, map_location="cpu", weights_only=False)
        memories = saved["memories"]
        if len(memories) != len(windows):
            raise RuntimeError(f"{mem_path} has {len(memories)} memories for {len(windows)} windows")
    else:
        unique: dict[str, torch.Tensor] = {}
        memories = []
        started = time.time()
        for index, window in enumerate(windows):
            key = str(window.get("memory_key", window["id"]))
            if key not in unique:
                unique[key] = runtime.compress(window["h"])
                print(
                    json.dumps(
                        {
                            "event": "compress",
                            "task": task,
                            "setting": setting,
                            "done": index + 1,
                            "n": len(windows),
                            "unique": len(unique),
                            "memory": list(unique[key].shape),
                            "elapsed_s": round(time.time() - started, 1),
                        }
                    ),
                    flush=True,
                )
            memories.append(unique[key])
        tmp = mem_path.with_suffix(".pt.tmp")
        torch.save({"memories": memories, "ids": [item["id"] for item in windows]}, tmp)
        tmp.replace(mem_path)
    for memory in memories:
        if tuple(memory.shape) != tuple(memories[0].shape):
            raise RuntimeError("refusing to swap memories of different lengths")
    mean_soft = mean_softprompt(memories, windows)
    geometry = geometry_for_windows(memories, windows)
    done: dict[str, dict[str, Any]] = {}
    if row_path.is_file():
        with row_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    done[str(row["sample_id"])] = row
    started = time.time()
    with row_path.open("a", encoding="utf-8") as handle:
        for index, window in enumerate(windows):
            if window["id"] in done:
                continue
            partner = choose_partner(index, groups)
            if partner is None:
                raise RuntimeError("no mismatch partner from a different document")
            history, recent, target = window["h"], window["r"], window["y"]
            nll = {
                "FullContext": runtime.nll(torch.cat([history, recent]), target, None),
                "RecentOnly": runtime.nll(recent, target, None),
                "GoldMemory": runtime.nll(recent, target, memories[index]),
                "MismatchMemory": runtime.nll(recent, target, memories[partner]),
                "MeanMemory": runtime.nll(recent, target, mean_soft),
            }
            record = {
                "task": task,
                "setting": setting,
                "sample_id": window["id"],
                "group_id": window["group_id"],
                "partner_sample_id": windows[partner]["id"],
                "partner_group_id": windows[partner]["group_id"],
                "partner_shift": (partner - index) % len(windows),
                "lengths": {
                    "h": int(history.numel()),
                    "r": int(recent.numel()),
                    "y": int(target.numel()),
                    "soft": int(memories[index].size(1)),
                    "segments": compute_num_segments(int(history.numel())),
                },
                "nll": nll,
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            done[window["id"]] = record
            if index % 8 == 0:
                print(
                    json.dumps(
                        {
                            "event": "score",
                            "task": task,
                            "setting": setting,
                            "done": index + 1,
                            "n": len(windows),
                            "gold": nll["GoldMemory"],
                            "mismatch": nll["MismatchMemory"],
                            "recent": nll["RecentOnly"],
                            "elapsed_s": round(time.time() - started, 1),
                        }
                    ),
                    flush=True,
                )
    return [done[window["id"]] for window in windows], geometry


def run_cpu_tests() -> None:
    if compute_num_segments(2048) != 4 or compute_num_segments(1024) != 2 or compute_num_segments(64) != 1:
        raise RuntimeError("segment count does not match mem=128 and rate=4")
    if abs(SCALING - 32 / 512) > 0:
        raise RuntimeError("LoRA scaling is not alpha/r")
    base = nn.Linear(6, 4, bias=False)
    with torch.no_grad():
        base.weight.copy_(torch.arange(24, dtype=torch.float32).reshape(4, 6) / 100)
    a = torch.arange(3 * 6, dtype=torch.float32).reshape(3, 6) / 50
    b = torch.arange(4 * 3, dtype=torch.float32).reshape(4, 3) / 70
    layer = LoraLinear(base, a, b, 0.25)
    x = torch.arange(2 * 6, dtype=torch.float32).reshape(2, 6) / 10
    layer.enabled = True
    got = layer(x)
    expect = base(x) + (x @ a.t() @ b.t()) * 0.25
    if float((got - expect).abs().max()) > 1e-6:
        raise RuntimeError("LoRA delta does not match (alpha/r) B A")
    layer.enabled = False
    if float((layer(x) - base(x)).abs().max()) != 0.0:
        raise RuntimeError("disabled LoRA still changes the output")
    print(json.dumps({"event": "cpu_tests", "status": "passed"}), flush=True)


def hash_checkpoint(checkpoint: Path, out_dir: Path) -> None:
    payload = {
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "base_config_sha256": sha256_file(BASE_DIR / "config.json"),
    }
    write_json(out_dir / "sha256.json", payload)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            f"{MOC_ROOT}/omni-agent-memory/outputs/public_compressor_audit/icae_mistral_7b"
        ),
    )
    parser.add_argument("--checkpoint", choices=sorted(CHECKPOINTS), default="pretrained")
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="full merged safetensors for reload eval (overrides --checkpoint file)",
    )
    parser.add_argument(
        "--pilot-weights",
        type=Path,
        default=None,
        help="partial pilot delta merged onto CHECKPOINTS[--checkpoint] before eval",
    )
    parser.add_argument("--natural-n", type=int, default=200)
    parser.add_argument("--cpu-tests-only", action="store_true")
    parser.add_argument("--tasks", default="swe,natural")
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run_cpu_tests()
    if args.cpu_tests_only:
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the ICAE audit")

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = CHECKPOINTS[args.checkpoint]
    if args.pilot_weights is not None:
        from safetensors.torch import load_file, save_file

        merged = out_dir / "merged_reload.safetensors"
        base_state = dict(load_file(str(checkpoint)))
        delta = load_file(str(args.pilot_weights))
        unexpected = [k for k in delta if k not in base_state]
        if unexpected:
            raise RuntimeError(f"pilot merge unexpected keys ({len(unexpected)}): {unexpected[:5]}")
        merged_keys = list(delta.keys())
        state = {**base_state, **delta}
        write_json(
            out_dir / "pilot_merge_audit.json",
            {
                "base": str(checkpoint),
                "pilot_delta": str(args.pilot_weights),
                "n_overlap_updated": len(merged_keys),
                "unexpected_in_delta": unexpected,
            },
        )
        save_file(state, str(merged))
        checkpoint = merged
    if args.checkpoint_path is not None:
        checkpoint = args.checkpoint_path
    tasks = {item.strip() for item in args.tasks.split(",") if item.strip()}
    Thread(target=hash_checkpoint, args=(checkpoint, out_dir), daemon=True).start()
    import transformers

    write_json(
        out_dir / "run_config.json",
        {
            "checkpoint": str(checkpoint),
            "checkpoint_role": args.checkpoint,
            "base": str(BASE_DIR),
            "source": f"{MOC_ROOT}/compressors/icae-main/code/icae_v2/modeling_icae_multi_span.py",
            "mem_size": MEM_SIZE,
            "mean_compression_rate": MEAN_RATE,
            "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "scaling": SCALING, "targets": ["q_proj", "v_proj"]},
            "decoder": "adapter disabled; inputs_embeds = memory hidden states then R then Y; no [INST] and no ae/ft token",
            "attention": "sdpa",
            "dtype": "bfloat16",
            "split_policy": "swe val only; locomo validation conv-47/conv-48; compact-bench first 40 sha256(sample_id) dev sessions; confirm and test unread for scoring",
            "n_boot": 10000,
            "natural_n": args.natural_n,
            "tasks": sorted(tasks),
            "python": sys.executable,
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.cuda.get_device_name(0),
            "not_scored": str(CHECKPOINTS["ft"] if args.checkpoint == "pretrained" else CHECKPOINTS["pretrained"]),
        },
    )
    runtime, tokenizer = load_runtime(checkpoint)
    gate = gpu_gate(runtime, checkpoint)
    write_json(out_dir / "unit_test.json", gate)
    print(json.dumps({"event": "gpu_gate", **gate}), flush=True)

    summary: dict[str, Any] = {}
    if "swe" in tasks:
        from transformers import AutoTokenizer

        minicpm = AutoTokenizer.from_pretrained(MINICPM_DIR, trust_remote_code=True, local_files_only=True)
        rows = load_swe_val(SWE_CACHE, minicpm, tokenizer, out_dir / "swe_val_mistral_tokens.pt")
        summary["swe"] = {"n_source": len(rows)}
        for name, history, recent in (
            ("1a_r128", 2048, 128),
            ("1a_r512", 2048, 512),
            ("1b_r128", 4096, 128),
            ("1b_r512", 4096, 512),
        ):
            segments = 1 if history <= 2048 else 2
            windows = make_swe_windows(rows, history, recent, TARGET, segments)
            print(json.dumps({"event": "windows", "task": "swe", "setting": name, "n": len(windows)}), flush=True)
            if len(windows) < 32:
                raise RuntimeError(f"swe {name} kept only {len(windows)} samples")
            scored, geometry = score(runtime, windows, "swe", name, out_dir)
            summary["swe"][name] = {
                "decomposition": decompose(scored),
                "geometry": geometry,
                "lengths": length_summary(scored),
                "n_kept": len(windows),
            }
            write_json(out_dir / "summary.json", summary)

    if "natural" in tasks:
        docs = load_compact_dev_text(COMPACT_PATH, tokenizer, 40)
        kept = sum(doc["kept_chars"] for doc in docs)
        total = sum(doc["total_chars"] for doc in docs)
        summary["compact_bench_dev"] = {
            "n_docs": len(docs),
            "kept_char_fraction": kept / total if total else None,
            "token_counts": [int(doc["ids"].numel()) for doc in docs],
        }
        for name, history in (("s1", 2048), ("s2", 4096)):
            summary["compact_bench_dev"][name] = {}
            for recent in (64, 256, 512):
                windows = continuation_windows(docs, history, recent, TARGET, args.natural_n)
                print(
                    json.dumps({"event": "windows", "task": "compact", "setting": f"{name}_r{recent}", "n": len(windows)}),
                    flush=True,
                )
                if len(windows) < 40:
                    summary["compact_bench_dev"][name][f"r{recent}"] = {
                        "n": len(windows),
                        "skipped": "fewer than 40 disjoint windows",
                    }
                    write_json(out_dir / "summary.json", summary)
                    continue
                scored, geometry = score(runtime, windows, "compact", f"{name}_r{recent}", out_dir)
                summary["compact_bench_dev"][name][f"r{recent}"] = {
                    "decomposition": decompose(scored),
                    "geometry": geometry,
                    "lengths": length_summary(scored),
                    "n": len(scored),
                }
                write_json(out_dir / "summary.json", summary)
        dialogues, _questions = load_locomo_validation(LOCOMO_PATH, LOCOMO_VAL_IDS, tokenizer)
        locomo_docs = [{"sample_id": row["sample_id"], "ids": row["ids"]} for row in dialogues]
        summary["locomo_validation_continuation"] = {
            "n_dialogues": len(dialogues),
            "dialogue_tokens": {row["sample_id"]: int(row["ids"].numel()) for row in dialogues},
            "ids": sorted(row["sample_id"] for row in dialogues),
        }
        for name, history in (("s1", 2048), ("s2", 4096)):
            summary["locomo_validation_continuation"][name] = {}
            for recent in (64, 256, 512):
                windows = continuation_windows(locomo_docs, history, recent, TARGET, 10_000)
                n_docs = len({window["group_id"] for window in windows})
                if len(windows) < 2 or n_docs < 2:
                    summary["locomo_validation_continuation"][name][f"r{recent}"] = {
                        "n": len(windows),
                        "n_docs": n_docs,
                        "skipped": "need two documents",
                    }
                    continue
                scored, geometry = score(runtime, windows, "locomo_lm", f"{name}_r{recent}", out_dir)
                summary["locomo_validation_continuation"][name][f"r{recent}"] = {
                    "decomposition": decompose(scored),
                    "geometry": geometry,
                    "lengths": length_summary(scored),
                    "n": len(scored),
                }
                write_json(out_dir / "summary.json", summary)
    dump_per_sample(out_dir)
    write_json(out_dir / "summary.json", summary)
    print(json.dumps({"event": "done", "output": str(out_dir)}), flush=True)


if __name__ == "__main__":
    main()
