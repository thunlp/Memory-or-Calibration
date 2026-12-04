#!/usr/bin/env python3
"""In-domain Alpaca+ five-arm audit for llama-7b-gist-1.

The long-context audit fixes |H|=1024. This run uses the decoder-only
template in gisting-main/src/data/alpaca/collator.py (DataCollatorForAlpacaCLM,
k=1):

    Instruction: {instruction}
    <GIST>
    Input: {input}
    Output:
    {output}</s>

An empty input omits the Input line. NLL is the output field plus the LLaMA
eos id, never the words "Output:". The published tokenizer_config leaves
bos/eos/unk as empty strings, so those ids collapse to 0. Sentencepiece and
trainer_seq2seq.py use bos=1 and eos=2; this script restores those ids.
Mismatch passes the donor gist index as gist_offset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_public_autocompressor import (  # noqa: E402
    choose_partner,
    decompose,
    geometry_for_windows,
    length_summary,
    mean_softprompt,
    write_json,
)
from audit_public_gist import (  # noqa: E402
    DIFF_DIR,
    GIST_ID,
    MAX_POSITION,
    NUM_GIST,
    WEIGHT_SUM,
    WEIGHT_SUM_ATOL,
    GistAuditor,
    load_recovered,
    prepare_tokenizer,
)

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
ALPACA_PATH = Path(
    f"{MOC_ROOT}/compressors/gisting-main/data/alpaca_plus/alpaca_plus_validation_unseen.json"
)
RECOVERED_DIR = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/public_compressor_audit/gist_llama_7b")
BOS_ID = 1
EOS_ID = 2
N_SAMPLES = 200


def instruction_group_id(instruction: str) -> str:
    return "alpaca_instr:" + hashlib.sha256(instruction.encode("utf-8")).hexdigest()[:12]


def restore_llama_special_tokens(tokenizer) -> None:
    """Undo the empty-string bos/eos/unk in the published gist tokenizer config."""
    tokenizer.bos_token = "<s>"
    tokenizer.eos_token = "</s>"
    tokenizer.unk_token = "<unk>"
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_bos_token = True
    tokenizer.add_eos_token = False
    tokenizer.model_max_length = 10**9
    if tokenizer.bos_token_id != BOS_ID or tokenizer.eos_token_id != EOS_ID:
        raise RuntimeError(
            f"special ids bos={tokenizer.bos_token_id} eos={tokenizer.eos_token_id}, expected 1 and 2"
        )
    if tokenizer.convert_tokens_to_ids("<GIST>") != GIST_ID:
        raise RuntimeError("gist token is not id 32000")


def official_prompt(example: dict[str, Any]) -> str:
    instruction = str(example["instruction"])
    text_in = str(example.get("input") or "")
    if text_in:
        return f"Instruction: {instruction}\n<GIST>\nInput: {text_in}\nOutput:"
    return f"Instruction: {instruction}\n<GIST>\nOutput:"


def build_windows(tokenizer, n: int = N_SAMPLES) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = json.loads(ALPACA_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RuntimeError(f"{ALPACA_PATH} is not a JSON list")
    windows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for index, example in enumerate(data):
        if len(windows) >= n:
            break
        output = str(example.get("output") or "")
        if not output.strip():
            skipped.append({"index": index, "reason": "empty_output"})
            continue
        prompt = official_prompt(example)
        ids = tokenizer(prompt, truncation=False)["input_ids"]
        gist_at = [pos for pos, token in enumerate(ids) if token == GIST_ID]
        if len(gist_at) != 1:
            skipped.append({"index": index, "reason": f"gist_count_{len(gist_at)}"})
            continue
        gist_pos = gist_at[0]
        history = ids[:gist_pos]
        recent = ids[gist_pos + 1 :]
        target = tokenizer(output, add_special_tokens=False, truncation=False)["input_ids"] + [EOS_ID]
        if not history or not recent or len(target) < 2:
            skipped.append({"index": index, "reason": "empty_span"})
            continue
        if history[0] != BOS_ID:
            raise RuntimeError(f"sample {index} prompt does not start with bos id {BOS_ID}")
        if EOS_ID in recent or GIST_ID in recent or GIST_ID in target:
            skipped.append({"index": index, "reason": "special_in_continuation"})
            continue
        if len(history) + NUM_GIST + len(recent) + len(target) > MAX_POSITION:
            skipped.append({"index": index, "reason": "over_2048"})
            continue
        windows.append(
            {
                "id": f"alpaca_plus_unseen#{index:04d}",
                # Hash of the instruction: groups windows by instruction without
                # writing the instruction text into the released rows.
                "group_id": instruction_group_id(str(example["instruction"])),
                "memory_key": f"alpaca_plus_unseen#{index:04d}",
                "source_index": index,
                "source": str(example.get("source") or ""),
                "has_input": bool(str(example.get("input") or "")),
                "h": torch.tensor(history, dtype=torch.long),
                "r": torch.tensor(recent, dtype=torch.long),
                "y": torch.tensor(target, dtype=torch.long),
            }
        )
    if len(windows) != n:
        raise RuntimeError(f"built {len(windows)} windows, need {n}; skipped={skipped[:8]}")
    meta = {
        "n_file": len(data),
        "n": len(windows),
        "skipped": skipped,
        "n_with_input": sum(bool(item["has_input"]) for item in windows),
        "n_unique_instructions": len({item["group_id"] for item in windows}),
        "source_index_first": windows[0]["source_index"],
        "source_index_last": windows[-1]["source_index"],
    }
    return windows, meta


def assert_checksum() -> dict[str, Any]:
    marker = RECOVERED_DIR / "recovered_checksum.json"
    weights = RECOVERED_DIR / "recovered_bf16.pt"
    if not marker.is_file() or not weights.is_file():
        raise SystemExit(f"recovered gist weights are missing under {RECOVERED_DIR}")
    saved = json.loads(marker.read_text(encoding="utf-8"))
    allsum = float(saved["allsum"])
    if not saved.get("passed") or abs(allsum - WEIGHT_SUM) > WEIGHT_SUM_ATOL:
        raise SystemExit(f"refusing to score: gist checksum {allsum} failed atol {WEIGHT_SUM_ATOL}")
    saved["tighter_atol_1e-2"] = abs(allsum - WEIGHT_SUM) <= 1e-2
    return saved


def score_alpaca(auditor: GistAuditor, windows: list[dict[str, Any]], out_dir: Path):
    mem_path = out_dir / "memories_alpaca_plus.pt"
    row_path = out_dir / "rows_alpaca_plus.jsonl"
    groups = [str(item["group_id"]) for item in windows]
    if len(set(groups)) < 2:
        raise RuntimeError("Alpaca windows need at least two distinct instructions")
    if mem_path.is_file():
        saved = torch.load(mem_path, map_location="cpu", weights_only=False)
        memories = saved["memories"]
        gist_indices = saved["gist_indices"]
        if saved.get("ids") != [item["id"] for item in windows]:
            raise RuntimeError(f"{mem_path} does not match these 200 windows")
    else:
        memories = []
        gist_indices = []
        started = time.time()
        for index, window in enumerate(windows):
            packed, gist_index = auditor.compress_any(window["h"])
            if gist_index != int(window["h"].numel()):
                raise RuntimeError(f"{window['id']} gist index {gist_index} != |H|")
            memories.append(packed)
            gist_indices.append(int(gist_index))
            if index % 20 == 0 or index + 1 == len(windows):
                print(
                    json.dumps(
                        {
                            "event": "compress",
                            "done": index + 1,
                            "n": len(windows),
                            "gist_index": int(gist_index),
                            "elapsed_s": round(time.time() - started, 1),
                        }
                    ),
                    flush=True,
                )
        tmp = mem_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "memories": memories,
                "gist_indices": gist_indices,
                "ids": [item["id"] for item in windows],
            },
            tmp,
        )
        tmp.replace(mem_path)
    mean_packed = mean_softprompt(memories, windows).float().cpu()
    geometry = geometry_for_windows(memories, windows)
    geometry["memory_layout"] = "layers x {key,value} x heads x gist_tokens x head_dim"
    geometry["gist_tokens"] = NUM_GIST
    done: dict[str, dict[str, Any]] = {}
    if row_path.is_file():
        with row_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    done[str(row["sample_id"])] = row
    started = time.time()
    n_index_diff = 0
    with row_path.open("a", encoding="utf-8") as handle:
        for index, window in enumerate(windows):
            if window["id"] in done:
                partner = choose_partner(index, groups)
                if partner is not None and gist_indices[partner] != gist_indices[index]:
                    n_index_diff += 1
                continue
            partner = choose_partner(index, groups)
            if partner is None:
                raise RuntimeError("no mismatch partner with a different instruction")
            history, recent, target = window["h"], window["r"], window["y"]
            gist = torch.full((NUM_GIST,), GIST_ID, dtype=torch.long)
            own = (memories[index], gist_indices[index])
            other = (memories[partner], gist_indices[partner])
            if gist_indices[partner] != gist_indices[index]:
                n_index_diff += 1
            nll = {
                "FullContext": auditor.nll(torch.cat([history, gist, recent]), target, None),
                "RecentOnly": auditor.nll(recent, target, None),
                "GoldMemory": auditor.nll(recent, target, own),
                "MismatchMemory": auditor.nll(recent, target, other),
                "MeanMemory": auditor.nll(recent, target, (mean_packed, gist_indices[index])),
            }
            record = {
                "task": "alpaca_plus",
                "setting": "validation_unseen_k1",
                "sample_id": window["id"],
                "group_id": window["group_id"],
                "source_index": window["source_index"],
                "source": window["source"],
                "has_input": window["has_input"],
                "partner_sample_id": windows[partner]["id"],
                "partner_group_id": windows[partner]["group_id"],
                "partner_shift": (partner - index) % len(windows),
                "gist_index": gist_indices[index],
                "partner_gist_index": gist_indices[partner],
                "lengths": {
                    "h": int(history.numel()),
                    "r": int(recent.numel()),
                    "y": int(target.numel()),
                    "soft": NUM_GIST,
                },
                "nll": nll,
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            done[window["id"]] = record
            if index % 8 == 0 or index + 1 == len(windows):
                print(
                    json.dumps(
                        {
                            "event": "score",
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
    ordered = [done[window["id"]] for window in windows]
    geometry["n_pairs_gist_index_differs"] = n_index_diff
    return ordered, geometry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            f"{MOC_ROOT}/omni-agent-memory/outputs/public_compressor_audit/gist_llama_7b_alpaca"
        ),
    )
    parser.add_argument("--n", type=int, default=N_SAMPLES)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.n != N_SAMPLES:
        raise SystemExit(f"this audit is fixed at {N_SAMPLES} samples")
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = prepare_tokenizer()
    restore_llama_special_tokens(tokenizer)
    windows, meta = build_windows(tokenizer, args.n)
    write_json(out_dir / "window_meta.json", meta)
    print(json.dumps({"event": "windows", **meta}, ensure_ascii=False), flush=True)
    if args.build_only:
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the Alpaca Gist audit")
    checksum = assert_checksum()
    write_json(
        out_dir / "run_config.json",
        {
            "model": "llama-7b-gist-1",
            "diff": str(DIFF_DIR),
            "recovered_weights": str(RECOVERED_DIR / "recovered_bf16.pt"),
            "checksum_allsum": checksum.get("allsum"),
            "checksum_atol": WEIGHT_SUM_ATOL,
            "checksum_tighter_atol_1e-2": checksum.get("tighter_atol_1e-2"),
            "scoring_dtype": "float32",
            "data": str(ALPACA_PATH),
            "split": "alpaca_plus_validation_unseen",
            "n": args.n,
            "selection": "first 200 records in file order with a non-empty output and one gist token",
            "template": "Instruction: {instruction}\\n<GIST>\\nInput: {input}\\nOutput: {output}</s>",
            "empty_input_template": "Instruction: {instruction}\\n<GIST>\\nOutput: {output}</s>",
            "template_source": "gisting-main/src/data/alpaca/collator.py DataCollatorForAlpacaCLM",
            "k": NUM_GIST,
            "bos_id": BOS_ID,
            "eos_id": EOS_ID,
            "nll": "output field tokens plus eos; Output: stays in the recent context",
            "full_context": "[H, <GIST>, R, Y] with standard causal attention",
            "recent_only": "[R, Y] from position 0, no extra bos",
            "gold": "gist KV of H, continuation R+Y, gist_offset=|H|",
            "mismatch": "donor gist KV with the donor gist index as gist_offset",
            "mean": "mean gist KV applied at the receiver gist index; lengths differ so RoPE phases differ",
            "window_meta": meta,
        },
    )
    device = torch.device("cuda")
    model = load_recovered(RECOVERED_DIR / "recovered_bf16.pt", device, torch.float32)
    auditor = GistAuditor(model, device)
    rows, geometry = score_alpaca(auditor, windows, out_dir)
    summary = {
        "alpaca_plus_validation_unseen": {
            "n": len(rows),
            "lengths": length_summary(rows),
            "decomposition": decompose(rows),
            "geometry": geometry,
            "window_meta": meta,
        }
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps({"event": "done", "summary": summary["alpaca_plus_validation_unseen"]["decomposition"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
