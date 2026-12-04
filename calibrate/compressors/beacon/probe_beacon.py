#!/usr/bin/env python3
"""Minimal GPU probe for the released Activation Beacon checkpoint.

Goal: prove, before writing the full audit, that
  1. the checkpoint loads with transformers 4.46 + trust_remote_code + SDPA,
  2. the official README usage (infbench generation) runs,
  3. `_enable_beacon=False` really is the vanilla LM path,
  4. a "lossless" beacon configuration reproduces the vanilla full-context NLL,
  5. compressed memory (ratio 8) produces a finite NLL with a sane memory size.

Writes one JSON blob to --out plus a readable log on stdout.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch


def nll_native(model, context, target) -> tuple[float, int]:
    """Mean NLL of target tokens with the plain LM (no beacon), fp32 logits."""
    ids = torch.cat([context, target]).view(1, -1)
    labels = torch.full_like(ids, -100)
    labels[0, context.numel() - 1 : context.numel() + target.numel() - 1] = target
    model._enable_beacon = False
    try:
        with torch.inference_mode():
            # This checkpoint's native path does not build position_ids itself.
            position_ids = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
            out = model(input_ids=ids, position_ids=position_ids, labels=labels, use_cache=False)
    finally:
        model._enable_beacon = True
    return float(out.loss), int((labels != -100).sum())


def nll_beacon(model, context, target, ratio: int, window: int, stride: int) -> tuple[float, int, list]:
    ids = torch.cat([context, target]).view(1, -1)
    labels = torch.full_like(ids, -100)
    labels[0, context.numel() :] = target
    model.memory.set(
        beacon_ratio=[ratio],
        beacon_ratio_mix="sequence",
        beacon_window=window,
        beacon_stride=stride,
    )
    model.memory.reset()
    with torch.inference_mode():
        out = model(input_ids=ids, labels=labels, use_cache=False)
    sizes = list(model.memory._all_beacon_sizes)
    return float(out.loss), int((labels != -100).sum()), sizes


def nll_full_sequence(model, ids: torch.Tensor, mode: str, ratio: int = 0, window: int | None = None, stride: int | None = None):
    """Mean next-token NLL over `ids[1:]` for the whole sequence.

    mode="native" uses the plain LM path (`_enable_beacon=False`).
    mode="beacon" uses the beacon wrapper with the given window/stride/ratio.
    """
    ids = ids.view(1, -1)
    length = int(ids.numel())
    if mode == "native":
        labels = torch.full_like(ids, -100)
        labels[0, : length - 1] = ids[0, 1:]
        model._enable_beacon = False
        try:
            with torch.inference_mode():
                position_ids = torch.arange(length, device=ids.device).unsqueeze(0)
                out = model(input_ids=ids, position_ids=position_ids, labels=labels, use_cache=False)
        finally:
            model._enable_beacon = True
        return float(out.loss), int((labels != -100).sum())
    if mode == "beacon":
        # prepare() shifts labels left by one, so pass token ids as labels.
        labels = ids.clone()
        model.memory.set(
            beacon_ratio=[ratio],
            beacon_ratio_mix="sequence",
            beacon_window=window or length,
            beacon_stride=stride or length,
        )
        model.memory.reset()
        with torch.inference_mode():
            out = model(input_ids=ids, labels=labels, use_cache=False)
        return float(out.loss), int(labels.numel()) - 1
    raise ValueError(mode)


_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=f"{MOC_ROOT}/compressors/beacon-qwen-2-7b-instruct")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "gate_a_probe.json")
    parser.add_argument("--seq", type=int, default=2816, help="context+target tokens for the NLL probe")
    parser.add_argument("--gen", action="store_true", help="also run the README infbench generation")
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    report: dict = {"model_dir": args.model_dir, "torch": torch.__version__}
    import transformers

    report["transformers"] = transformers.__version__
    report["cuda"] = torch.cuda.is_available()
    report["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        attn_implementation="sdpa",
    )
    model.to("cuda").eval()
    report["load_seconds"] = round(time.time() - t0, 1)
    cfg = model.config
    report["config"] = {
        key: getattr(cfg, key)
        for key in (
            "beacon_window",
            "beacon_stride",
            "beacon_ratio",
            "beacon_ratio_mix",
            "beacon_attn",
            "beacon_pos",
            "beacon_param",
            "beacon_sink_size",
            "max_position_embeddings",
        )
        if hasattr(cfg, key)
    }
    report["has_enable_beacon_attr"] = hasattr(model, "_enable_beacon")
    report["memory_type"] = type(model.memory).__name__
    report["attn_impl"] = model.config._attn_implementation

    example = json.loads((Path(args.model_dir) / "infbench.json").read_text())
    context_text = example["context"]
    tokens = tokenizer(context_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    report["infbench_tokens"] = int(tokens.numel())
    need = args.seq
    if tokens.numel() < need + 8:
        repeat = (need + 8) // max(1, tokens.numel()) + 1
        tokens = tokens.repeat(repeat)
    context = tokens[: need - 256].to("cuda")
    target = tokens[need - 256 : need].to("cuda")
    report["probe_lengths"] = {"context": int(context.numel()), "target": int(target.numel())}

    native, n_native = nll_native(model, context, target)
    report["nll_native_full"] = native
    report["nll_native_valid_tokens"] = n_native

    # Lossless beacon: one window covering the whole sequence, ratio 0 keeps raw KV.
    total = int(context.numel() + target.numel())
    full, n_full, sizes_full = nll_beacon(model, context, target, ratio=0, window=total, stride=total)
    report["nll_beacon_lossless"] = full
    report["nll_beacon_lossless_valid_tokens"] = n_full
    report["beacon_lossless_sizes"] = sizes_full
    report["gap_lossless_vs_native"] = abs(full - native)

    # Recent-only: [R, Y] through the beacon wrapper with ratio 0, i.e. no beacon
    # tokens are inserted and the window covers the whole sequence.
    recent_ctx = context[2048:]
    recent_total = int(recent_ctx.numel() + target.numel())
    recent, n_recent, sizes_recent = nll_beacon(
        model, recent_ctx, target, ratio=0, window=recent_total, stride=recent_total
    )
    native_recent, _ = nll_native(model, recent_ctx, target)
    report["nll_beacon_recent_only"] = recent
    report["nll_native_recent_only"] = native_recent
    report["gap_recent_only"] = abs(recent - native_recent)
    report["beacon_recent_sizes"] = sizes_recent

    # Compressed memory at ratio 8 (history 2048, recent 512, target 256).
    hist, recent_ids, tgt = context[:2048], context[2048:], target
    comp, n_comp, sizes_comp = nll_beacon(model, hist, torch.cat([recent_ids, tgt]), ratio=8, window=2048, stride=2048)
    report["nll_beacon_ratio8"] = comp
    report["nll_beacon_ratio8_valid_tokens"] = n_comp
    report["beacon_ratio8_sizes"] = sizes_comp
    report["beacon_ratio8_memory_tokens"] = sum(s for s in sizes_comp if s > 0)

    if args.gen:
        model._enable_beacon = True
        model.memory.set(beacon_ratio=[8], beacon_ratio_mix="sequence", beacon_window=2048, beacon_stride=2048)
        model.memory.reset()
        messages = [{"role": "user", "content": context_text}]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to("cuda")
        t1 = time.time()
        with torch.inference_mode():
            outputs = model.generate(
                **inputs, do_sample=False, top_p=1, temperature=1, max_new_tokens=20
            )[:, inputs["input_ids"].shape[1] :]
        report["infbench_generation"] = {
            "input_length": int(inputs["input_ids"].shape[1]),
            "seconds": round(time.time() - t1, 1),
            "prediction": tokenizer.decode(outputs[0], skip_special_tokens=True),
            "reference_answer": example.get("answer"),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
