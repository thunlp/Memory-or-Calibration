#!/usr/bin/env python3
"""action-level — action-level (behavior) comparison of Recent / Gold / Mismatch.

Same windows and donor rule as the NLL five-arm audit; greedy decoding
(max_new=256, stop tokens from behavior_eval) and the vendor-aligned scorer
(`score_behavior_prediction`: tool_name_exact, tool_call_validity,
argument_key_f1, token_f1, exact_match).

Compressors:
  icae_pre / icae_ft  released Mistral-ICAE checkpoints (LoRA off at decode)
  beacon              Activation Beacon Qwen2-7B, ratio 8
  ac                  AutoCompressor Llama-2-7B (cached greedy)

Runs under torchrun (rank = shard); rank 0 merges and writes the summary.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
MISMATCH = f"{MOC_ROOT}/Memory-or-Calibration/mismatch_audit"
SUPP = f"{MOC_ROOT}/Memory-or-Calibration/experiments_supplement"
sys.path.insert(0, MISMATCH)

from behavior_eval import (  # noqa: E402
    evaluate_behavior_generation,
    score_behavior_prediction,
    stop_token_ids,
)

ARMS = ("Recent", "Gold", "Mismatch")

# ICAE special-token rows: 0..MEM_SIZE-1 slots, then ae, lm, ft.
ICAE_MEM = 128
AE_ROW = ICAE_MEM
FT_ROW = ICAE_MEM + 2
INST_PREFIX = [1, 733, 16289, 28793]       # <s>[INST]
INST_SUFFIX = [733, 28748, 16289, 28793]   # [/INST]


def choose_partner(index: int, groups: list[str]) -> int | None:
    for shift in range(1, len(groups)):
        partner = (index + shift) % len(groups)
        if groups[partner] != groups[index]:
            return partner
    return None


def ac_cached_greedy(model, prompt: torch.Tensor, softprompt: torch.Tensor | None, max_new: int) -> list[int]:
    """KV-cached greedy decode for AutoCompressor's softprompt API.

    The audit's `Auditor.greedy` re-runs the full prompt every step (quadratic,
    ~25 h for the full grid).  AutoCompressor's forward accepts
    `past_key_values={"past_key_values": ..., "softprompt": ...}` for exactly
    this incremental use; we verify token-for-token equality against the
    uncached loop on a pilot sample before trusting it.
    """
    import torch.nn.functional as F

    cur = prompt.view(1, -1)
    # The incremental API reads `softprompt.size(1)` from the cache dict, so the
    # Recent arm must pass an explicit empty softprompt rather than None.
    soft = (
        softprompt
        if softprompt is not None
        else torch.zeros(1, 0, model.config.hidden_size, device=cur.device, dtype=model.dtype)
    )
    generated: list[int] = []
    with torch.inference_mode():
        out = model(
            input_ids=cur,
            softprompt=soft,
            output_softprompt=True,
            use_cache=True,
            return_dict=True,
        )
        # With output_softprompt=True the model may already return the dict form.
        past = out.past_key_values if isinstance(out.past_key_values, dict) else {
            "past_key_values": out.past_key_values, "softprompt": soft
        }
        logits = out.logits[:, -1, :]
        for _ in range(max_new):
            nxt = int(logits.float().argmax())
            if nxt == model.config.eos_token_id:
                break
            generated.append(nxt)
            step = torch.tensor([[nxt]], device=cur.device)
            out = model(input_ids=step, past_key_values=past, use_cache=True, return_dict=True)
            past = out.past_key_values if isinstance(out.past_key_values, dict) else {
                "past_key_values": out.past_key_values, "softprompt": soft
            }
            logits = out.logits[:, -1, :]
    return generated


def merge_and_summarise(out_dir: Path, setting: str) -> dict | None:
    rows_by_id: dict[str, dict] = {}
    for part in sorted(out_dir.glob(f"per_sample_{setting}.rank*.jsonl")):
        for line in part.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows_by_id[str(row["sample_id"])] = row
    pooled = out_dir / f"per_sample_{setting}.jsonl"
    with pooled.open("w", encoding="utf-8") as handle:
        for key in sorted(rows_by_id):
            handle.write(json.dumps(rows_by_id[key], ensure_ascii=False, sort_keys=True) + "\n")
    rows = list(rows_by_id.values())
    if not rows:
        return None

    def metric(arm: str, name: str) -> list[float]:
        out = []
        for row in rows:
            value = (row.get("behavior") or {}).get(arm, {}).get(name)
            if value is not None:
                out.append(float(value))
        return out

    def boot(values: list[float], n_boot: int = 10000, seed: int = 42) -> dict:
        import random
        if not values:
            return {"n": 0, "mean": None}
        rng = random.Random(seed)
        n = len(values)
        means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
        return {"n": n, "mean": sum(values) / n,
                "ci95": [means[int(0.025 * (n_boot - 1))], means[int(0.975 * (n_boot - 1))]]}

    metrics = ("tool_name_exact", "tool_call_validity", "argument_key_f1", "token_f1", "exact_match")
    summary = {"setting": setting, "n": len(rows), "arms": {}}
    for arm in ARMS:
        summary["arms"][arm] = {name: boot(metric(arm, name)) for name in metrics}
    paired = {}
    for a, b in (("Gold", "Mismatch"), ("Gold", "Recent"), ("Mismatch", "Recent")):
        for name in ("tool_name_exact", "token_f1"):
            diffs = []
            for row in rows:
                behavior = row.get("behavior") or {}
                left = behavior.get(a, {}).get(name)
                right = behavior.get(b, {}).get(name)
                if left is not None and right is not None:
                    diffs.append(float(left) - float(right))
            paired[f"{a}_minus_{b}:{name}"] = boot(diffs)
    summary["paired"] = paired
    (out_dir / f"summary_{setting}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compressor", required=True, choices=("icae_pre", "icae_ft", "beacon", "ac"))
    parser.add_argument("--settings", default="1a_r512,1a_r128")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--ac-cached", action="store_true", help="use KV-cached greedy for AutoCompressor")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    settings = [item for item in args.settings.split(",") if item]

    if args.merge_only:
        combined = {}
        for setting in settings:
            block = merge_and_summarise(args.out_dir, setting)
            if block:
                combined[setting] = block
                print(json.dumps({"event": "summary", "setting": setting, "n": block["n"]}))
        (args.out_dir / "summary.json").write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n")
        return

    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)

    if args.compressor in ("icae_pre", "icae_ft"):
        from audit_public_autocompressor import MINICPM_DIR, SWE_CACHE, load_swe_val, make_swe_windows
        from audit_public_icae import CHECKPOINTS, load_runtime, set_lora

        checkpoint = CHECKPOINTS["pretrained" if args.compressor == "icae_pre" else "ft"]
        runtime, llama = load_runtime(checkpoint)
        set_lora(runtime.model, False)
        from transformers import AutoTokenizer

        minicpm = AutoTokenizer.from_pretrained(MINICPM_DIR, trust_remote_code=True)
        rows = load_swe_val(SWE_CACHE, minicpm, llama, args.out_dir / "swe_val_llama_tokens.pt")

        def run_setting(setting: str, recent: int) -> None:
            windows = make_swe_windows(rows, 2048, recent, 256, 1)
            groups = [str(window["group_id"]) for window in windows]
            if args.max_samples:
                windows = windows[: args.max_samples]
                groups = groups[: args.max_samples]
            part = args.out_dir / f"per_sample_{setting}.rank{rank}.jsonl"
            done = set()
            if part.is_file():
                done = {json.loads(line)["sample_id"] for line in part.read_text().splitlines() if line.strip()}
            started = time.time()
            with part.open("a", encoding="utf-8") as handle:
                for index in range(rank, len(windows), world):
                    window = windows[index]
                    sample_id = str(window["id"])
                    if sample_id in done:
                        continue
                    partner = choose_partner(index, groups)
                    if partner is None:
                        continue
                    own = runtime.compress(window["h"].to(runtime.device))
                    donor = runtime.compress(windows[partner]["h"].to(runtime.device))
                    # compress() enables the LoRA adapter; the vendor decoding
                    # branch runs with it disabled.
                    set_lora(runtime.model, False)
                    recent_ids = window["r"].view(1, -1).to(runtime.device)
                    target_ids = window["y"].view(1, -1).to(runtime.device)
                    recent_embeds = runtime.embed(recent_ids)
                    special = runtime.memory_embed.weight
                    if args.compressor == "icae_ft":
                        # Vendor `fine_tuned_inference.py`:
                        #   [INST] memory ft_token prompt [/INST] -> generate
                        prefix_embeds = runtime.embed(
                            torch.tensor(INST_PREFIX, device=runtime.device).unsqueeze(0))
                        ft_embed = special[FT_ROW].to(recent_embeds.dtype).view(1, 1, -1)
                        suffix_embeds = runtime.embed(
                            torch.tensor(INST_SUFFIX, device=runtime.device).unsqueeze(0))
                    else:
                        # Pretrained checkpoint: memory slots + ae token, with the
                        # recent text kept so that all three arms share a context.
                        ae_embed = special[AE_ROW].to(recent_embeds.dtype).view(1, 1, -1)
                    behavior = {}
                    for arm, memory in (("Recent", None), ("Gold", own), ("Mismatch", donor)):
                        if args.compressor == "icae_ft":
                            pieces = [prefix_embeds]
                            if memory is not None:
                                pieces.append(memory.to(device=runtime.device, dtype=recent_embeds.dtype))
                            pieces += [ft_embed, recent_embeds, suffix_embeds]
                        else:
                            pieces = []
                            if memory is not None:
                                pieces.append(memory.to(device=runtime.device, dtype=recent_embeds.dtype))
                            pieces += [recent_embeds, ae_embed]
                        embeds = torch.cat(pieces, dim=1)
                        mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=runtime.device)
                        result = evaluate_behavior_generation(
                            runtime.model,
                            llama,
                            embeds,
                            mask,
                            reference_ids=target_ids,
                            max_new_tokens=args.max_new,
                            eos_id=stop_token_ids(llama),
                            pad_id=llama.pad_token_id,
                            use_cache=True,
                        )
                        score = result["example_scores"][0]
                        behavior[arm] = {
                            "text": result["generated_text"][0],
                            **{key: score.get(key) for key in
                               ("tool_name_exact", "tool_call_validity", "argument_key_f1", "token_f1", "exact_match")},
                        }
                    handle.write(json.dumps({"sample_id": sample_id, "group_id": window["group_id"],
                                             "donor_sample_id": windows[partner]["id"],
                                             "behavior": behavior}, ensure_ascii=False, sort_keys=True) + "\n")
                    handle.flush()
                    if index % 20 == 0:
                        print(json.dumps({"event": "behavior", "setting": setting, "rank": rank,
                                          "done": len(done) + 1, "elapsed_s": round(time.time() - started, 1)}),
                              flush=True)

        for setting in settings:
            recent = 512 if setting.endswith("r512") else 128
            run_setting(setting, recent)
        return

    if args.compressor == "beacon":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_dir = f"{MOC_ROOT}/compressors/beacon-qwen-2-7b-instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, trust_remote_code=True, torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True,
        ).to(device).eval()
        windows_dir = Path(SUPP) / "beacon" / "windows"
        eos = stop_token_ids(tokenizer)

        def run_beacon(setting: str) -> None:
            windows = torch.load(windows_dir / f"beacon_windows_{setting}.pt", weights_only=False)
            if args.max_samples:
                windows = windows[: args.max_samples]
            groups = [str(window["group_id"]) for window in windows]
            part = args.out_dir / f"per_sample_{setting}.rank{rank}.jsonl"
            done = set()
            if part.is_file():
                done = {json.loads(line)["sample_id"] for line in part.read_text().splitlines() if line.strip()}
            started = time.time()
            with part.open("a", encoding="utf-8") as handle:
                for index in range(rank, len(windows), world):
                    window = windows[index]
                    sample_id = str(window["sample_id"])
                    if sample_id in done or window.get("donor_h") is None:
                        continue
                    r = window["r"].to(device)
                    y = window["y"]
                    behavior = {}
                    for arm, context in (("Recent", r), ("Gold", torch.cat([window["h"].to(device), r])),
                                         ("Mismatch", torch.cat([window["donor_h"].to(device), r]))):
                        model.memory.set(beacon_ratio=[8], beacon_ratio_mix="sequence",
                                         beacon_window=2048, beacon_stride=2048)
                        model.memory.reset()
                        ids = context.view(1, -1)
                        with torch.inference_mode():
                            gen = model.generate(
                                input_ids=ids,
                                attention_mask=torch.ones_like(ids),
                                do_sample=False, top_p=1, temperature=1,
                                max_new_tokens=args.max_new,
                                eos_token_id=eos[0] if eos else None,
                                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                            )[:, ids.shape[1] :]
                        prediction = tokenizer.decode(gen[0], skip_special_tokens=False)
                        reference = tokenizer.decode(y, skip_special_tokens=False)
                        score = score_behavior_prediction(
                            prediction, reference,
                            prediction_ids=gen[0].tolist(), reference_ids=y.tolist(),
                            tokenizer=tokenizer, eos_id=eos, pad_id=tokenizer.pad_token_id,
                        )
                        behavior[arm] = {
                            "text": prediction,
                            **{key: score.get(key) for key in
                               ("tool_name_exact", "tool_call_validity", "argument_key_f1", "token_f1", "exact_match")},
                        }
                    handle.write(json.dumps({"sample_id": sample_id, "group_id": window["group_id"],
                                             "donor_sample_id": window.get("donor_sample_id"),
                                             "behavior": behavior}, ensure_ascii=False, sort_keys=True) + "\n")
                    handle.flush()
                    if index % 10 == 0:
                        print(json.dumps({"event": "behavior", "setting": setting, "rank": rank,
                                          "done": len(done) + 1, "elapsed_s": round(time.time() - started, 1)}),
                              flush=True)

        for setting in settings:
            run_beacon(setting)
        return

    if args.compressor == "ac":
        from audit_public_autocompressor import (
            MODEL_DIR,
            SOURCE_DIR,
            Auditor,
            load_model,
            make_swe_windows,
            load_swe_val,
        )
        from audit_public_autocompressor import SWE_CACHE, MINICPM_DIR
        from transformers import AutoTokenizer

        model, llama, device_ac = load_model(MODEL_DIR, SOURCE_DIR)
        auditor = Auditor(model, device_ac)
        minicpm = AutoTokenizer.from_pretrained(MINICPM_DIR, trust_remote_code=True)
        rows = load_swe_val(SWE_CACHE, minicpm, llama, args.out_dir / "swe_val_llama_tokens.pt")
        eos = stop_token_ids(llama)

        def run_ac(setting: str, recent: int) -> None:
            windows = make_swe_windows(rows, 2048, recent, 256, 1)
            groups = [str(window["group_id"]) for window in windows]
            if args.max_samples:
                windows = windows[: args.max_samples]
                groups = groups[: args.max_samples]
            part = args.out_dir / f"per_sample_{setting}.rank{rank}.jsonl"
            done = set()
            if part.is_file():
                done = {json.loads(line)["sample_id"] for line in part.read_text().splitlines() if line.strip()}
            started = time.time()
            with part.open("a", encoding="utf-8") as handle:
                for index in range(rank, len(windows), world):
                    window = windows[index]
                    sample_id = str(window["id"])
                    if sample_id in done:
                        continue
                    partner = choose_partner(index, groups)
                    if partner is None:
                        continue
                    own = auditor.compress(window["h"], window["segments"])
                    donor = auditor.compress(windows[partner]["h"], windows[partner]["segments"])
                    behavior = {}
                    for arm, memory in (("Recent", None), ("Gold", own), ("Mismatch", donor)):
                        if args.ac_cached:
                            ids = ac_cached_greedy(auditor.model, window["r"].to(auditor.device), memory, args.max_new)
                        else:
                            ids = auditor.greedy(window["r"], memory, args.max_new)
                        prediction = llama.decode(ids, skip_special_tokens=False)
                        reference = llama.decode(window["y"].tolist(), skip_special_tokens=False)
                        score = score_behavior_prediction(
                            prediction, reference, prediction_ids=ids,
                            reference_ids=window["y"].tolist(), tokenizer=llama,
                            eos_id=eos, pad_id=llama.pad_token_id,
                        )
                        behavior[arm] = {
                            "text": prediction,
                            **{key: score.get(key) for key in
                               ("tool_name_exact", "tool_call_validity", "argument_key_f1", "token_f1", "exact_match")},
                        }
                    handle.write(json.dumps({"sample_id": sample_id, "group_id": window["group_id"],
                                             "donor_sample_id": windows[partner]["id"],
                                             "behavior": behavior}, ensure_ascii=False, sort_keys=True) + "\n")
                    handle.flush()
                    if index % 2 == 0:
                        print(json.dumps({"event": "behavior", "setting": setting, "rank": rank,
                                          "done": len(done) + 1, "elapsed_s": round(time.time() - started, 1)}),
                              flush=True)

        for setting in settings:
            run_ac(setting, 512 if setting.endswith("r512") else 128)
        return

    raise SystemExit(f"unknown compressor {args.compressor}")


if __name__ == "__main__":
    main()
