#!/usr/bin/env python3
"""ICAE native [INST] template — ICAE instruction-tuned checkpoint under its native [INST] template.

The main audit scores the *pretrained* ICAE checkpoint with no instruction
wrapper (the objective it was released for).  Here we score the
instruction-tuned checkpoint `mistral_7b_ft_icae.safetensors` exactly as
`icae-main/code/icae_v2/fine_tuned_inference.py` does:

    [<s>[INST]]  <memory slots>  <ft_token>  <prompt>  [/INST]  <target>

with the LoRA adapter ON while compressing and OFF for decoding (the official
script wraps generation in `disable_adapter()`).

Arms (identical windows / donor rule as the main SWE audit):
    Recent    no memory slots
    Gold      memory slots from the sample's own history
    Mismatch  memory slots from a donor trajectory's history

This is a side-evidence grid (§3.2): one setting, H=2048, R=128.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
MISMATCH = f"{MOC_ROOT}/Memory-or-Calibration/mismatch_audit"
sys.path.insert(0, MISMATCH)

from audit_public_autocompressor import (  # noqa: E402
    MINICPM_DIR,
    SWE_CACHE,
    make_swe_windows,
)
from audit_public_icae import (  # noqa: E402
    CHECKPOINTS,
    MEM_SIZE,
    load_runtime,
    set_lora,
)

PREFIX = [1, 733, 16289, 28793]          # <s>[INST]
SUFFIX = [733, 28748, 16289, 28793]      # [/INST]
FT_ROW = MEM_SIZE + 2                    # ae, lm, ft are rows mem_size..mem_size+2
MAX_POSITION = 32768
TARGET = 256


def choose_partner(index: int, groups: list[str]) -> int | None:
    for shift in range(1, len(groups)):
        partner = (index + shift) % len(groups)
        if groups[partner] != groups[index]:
            return partner
    return None


def instruct_nll(
    runtime,
    recent: torch.Tensor,
    target: torch.Tensor,
    memory: torch.Tensor | None,
    raw_history: torch.Tensor | None = None,
) -> float:
    model = runtime.model
    device = runtime.device
    with torch.inference_mode():
        pieces = [runtime.embed(torch.tensor(PREFIX, device=device).unsqueeze(0))]
        if memory is not None:
            pieces.append(memory.to(device=device, dtype=model.dtype))
        elif raw_history is not None:
            pieces.append(runtime.embed(raw_history.view(1, -1)))
        ft = runtime.memory_embed.weight[FT_ROW].to(device=device, dtype=model.dtype).view(1, 1, -1)
        pieces.append(ft)
        pieces.append(runtime.embed(recent.view(1, -1)))
        pieces.append(runtime.embed(torch.tensor(SUFFIX, device=device).unsqueeze(0)))
        pieces.append(runtime.embed(target.view(1, -1)))
        embeds = torch.cat(pieces, dim=1)
        total = int(embeds.size(1))
        if total > MAX_POSITION:
            raise RuntimeError(f"instruct sequence {total} exceeds {MAX_POSITION}")
        logits = model(inputs_embeds=embeds, use_cache=False).logits
    n_target = int(target.numel())
    taken = logits[:, -(n_target + 1) : -1, :]
    if int(taken.size(1)) != n_target:
        raise RuntimeError(f"target slice {tuple(taken.shape)} != {n_target}")
    return float(
        F.cross_entropy(
            taken.float().reshape(-1, taken.size(-1)),
            target.reshape(-1).to(device),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=int, default=2048)
    parser.add_argument("--recent", type=int, default=128)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--with-raw", action="store_true",
                        help="also score raw-History Gold/Mismatch under the same [INST] template")
    parser.add_argument("--cpu-tests-only", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "icae_instruct_native_template",
    )
    args = parser.parse_args()
    if args.cpu_tests_only:
        assert FT_ROW == MEM_SIZE + 2
        print(json.dumps({"event": "cpu_tests", "status": "passed"}))
        return

    from transformers import AutoTokenizer

    from audit_public_autocompressor import load_swe_val

    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = CHECKPOINTS["ft"]
    runtime, llama = load_runtime(checkpoint)
    minicpm = AutoTokenizer.from_pretrained(MINICPM_DIR, trust_remote_code=True)
    rows = load_swe_val(SWE_CACHE, minicpm, llama, args.out_dir / "swe_val_llama_tokens.pt")
    windows = make_swe_windows(rows, args.history, args.recent, TARGET, 1)
    groups = [str(window["group_id"]) for window in windows]
    if args.limit:
        windows = windows[: args.limit]
        groups = groups[: args.limit]
    print(json.dumps({"event": "windows", "n": len(windows), "H": args.history, "R": args.recent}), flush=True)
    if len(windows) < 2:
        raise RuntimeError("need at least two windows")

    row_path = args.out_dir / "per_sample.jsonl"
    done = set()
    if row_path.is_file():
        for line in row_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["sample_id"])
    started = time.time()
    memories: dict[int, torch.Tensor] = {}
    for index, window in enumerate(windows):
        sample_id = str(window["id"])
        if sample_id in done:
            continue
        partner = choose_partner(index, groups)
        if partner is None:
            continue
        own = memories.get(index)
        if own is None:
            own = runtime.compress(window["h"].to(runtime.device))
            memories[index] = own
        donor = memories.get(partner)
        if donor is None:
            donor = runtime.compress(windows[partner]["h"].to(runtime.device))
            memories[partner] = donor
        recent = window["r"]
        target = window["y"]
        set_lora(runtime.model, False)
        nll = {
            "Recent": instruct_nll(runtime, recent, target, None),
            "Gold": instruct_nll(runtime, recent, target, own),
            "Mismatch": instruct_nll(runtime, recent, target, donor),
        }
        raw_nll = None
        if args.with_raw:
            raw_nll = {
                "RawRecent": nll["Recent"],
                "RawGold": instruct_nll(
                    runtime, recent, target, None, raw_history=window["h"]
                ),
                "RawMismatch": instruct_nll(
                    runtime, recent, target, None, raw_history=windows[partner]["h"]
                ),
            }
        record = {
            "task": "swe",
            "setting": f"instruct_h{args.history}_r{args.recent}",
            "sample_id": sample_id,
            "group_id": window["group_id"],
            "donor_sample_id": windows[partner]["id"],
            "donor_group_id": windows[partner]["group_id"],
            "lengths": {"h": int(window["h"].numel()), "r": int(recent.numel()), "y": int(target.numel()),
                        "memory": int(own.size(1))},
            "nll": nll,
            "raw_nll": raw_nll,
        }
        with row_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
        done.add(sample_id)
        if index % 10 == 0:
            print(json.dumps({"event": "score", "done": len(done), "n": len(windows),
                              "elapsed_s": round(time.time() - started, 1), **nll}), flush=True)

    records = [json.loads(line) for line in row_path.read_text().splitlines() if line.strip()]
    # Shared stdlib code, so the published summaries can be rebuilt from the rows
    # (calibrate/audit/native_template_summary.py; canonical paired bootstrap).
    from native_template_summary import summaries, write

    files = summaries(records, records if args.with_raw else None)
    write(files, args.out_dir)
    print(json.dumps(files, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
