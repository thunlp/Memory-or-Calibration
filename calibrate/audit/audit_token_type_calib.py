#!/usr/bin/env python3
"""Token-type and cross-domain checks for SWE calibration inflation.

Experiment A rescores AutoCompressor and pretrained ICAE on the published
SWE H=2048, R=512 cells and splits each target token into skeleton markup
or content. Experiment B, AutoCompressor only, adds a prose-memory arm and
a zero-vector arm.

The published cells keep 200 AutoCompressor windows and 197 ICAE windows.
The validation cache has 256 rows; the rest are shorter than H+R and were
not in the original audit. This script scores those same windows.

Per-token NLL was not stored. Memories were. Scoring reuses them and the
original partner ids.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_public_autocompressor import (  # noqa: E402
    Auditor,
    bootstrap_ratio,
    load_model,
    make_swe_windows,
    per_token_nll,
    target_logit_bounds,
)
from audit_public_icae import (  # noqa: E402
    CHECKPOINTS,
    ICAERuntime,
    load_runtime,
    set_lora,
)
from audit_metrics import paired_bootstrap_ci  # noqa: E402

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
AC_DIR = Path(
    f"{MOC_ROOT}/omni-agent-memory/outputs/public_compressor_audit/autocompressor_llama2_7b"
)
ICAE_DIR = Path(
    f"{MOC_ROOT}/omni-agent-memory/outputs/public_compressor_audit/icae_mistral_7b"
)
OUT_DIR = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/template_calib")
MODEL_DIR = Path(f"{MOC_ROOT}/compressors/AutoCompressor-Llama-2-7b-6k")
SOURCE_DIR = Path(f"{MOC_ROOT}/compressors/AutoCompressors-main")

TAG_RE = re.compile(r"</?[A-Za-z_][\w:.-]*(?:\s+[^<>]*?)?>", re.DOTALL)
ATTR_RE = re.compile(r"""([A-Za-z_][\w:.-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
SPECIAL_RE = re.compile(r"<\|[^|<>]+\|>")
CDATA_RE = re.compile(r"<!\[CDATA\[|\]\]>")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def token_pieces(tokenizer, ids: list[int]) -> tuple[str, list[str]]:
    """Text of each token, taken from successive full-prefix decodes."""
    pieces: list[str] = []
    prev = ""
    for end in range(1, len(ids) + 1):
        cur = tokenizer.decode(ids[:end], skip_special_tokens=False)
        if cur.startswith(prev):
            pieces.append(cur[len(prev) :])
            prev = cur
        else:
            piece = tokenizer.decode([ids[end - 1]], skip_special_tokens=False)
            pieces.append(piece)
            prev = prev + piece
    return prev, pieces


def skeleton_mask(text: str) -> list[bool]:
    """Markup and the whitespace that only separates markup.

    Skeleton: XML tag names and brackets, attribute names, quotes and equals
    signs, CDATA delimiters, and role markers such as <|im_end|>. Attribute
    values, text nodes, code, and natural language stay content. A whitespace
    character is skeleton unless both of its nearest non-whitespace sides are
    content.
    """
    flags = [False] * len(text)
    for match in SPECIAL_RE.finditer(text):
        for index in range(match.start(), match.end()):
            flags[index] = True
    for match in CDATA_RE.finditer(text):
        for index in range(match.start(), match.end()):
            flags[index] = True
    for match in TAG_RE.finditer(text):
        for index in range(match.start(), match.end()):
            flags[index] = True
        for attr in ATTR_RE.finditer(match.group(0)):
            group = 2 if attr.group(2) is not None else 3
            if attr.group(group) is None:
                continue
            for index in range(match.start() + attr.start(group), match.start() + attr.end(group)):
                flags[index] = False
    index = 0
    while index < len(text):
        if not text[index].isspace() or flags[index]:
            index += 1
            continue
        start = index
        while index < len(text) and text[index].isspace() and not flags[index]:
            index += 1
        left = start - 1
        while left >= 0 and text[left].isspace() and not flags[left]:
            left -= 1
        right = index
        left_content = left >= 0 and not flags[left]
        right_content = right < len(text) and not flags[right]
        if not (left_content and right_content):
            for cursor in range(start, index):
                flags[cursor] = True
    return flags


def label_ids(tokenizer, ids: list[int]) -> tuple[list[bool], str, list[str]]:
    text, pieces = token_pieces(tokenizer, ids)
    if sum(len(piece) for piece in pieces) != len(text):
        raise RuntimeError("token pieces do not cover the decoded target")
    char_flags = skeleton_mask(text)
    labels: list[bool] = []
    cursor = 0
    for piece in pieces:
        span = char_flags[cursor : cursor + len(piece)]
        cursor += len(piece)
        if not span:
            labels.append(False)
            continue
        skeleton_chars = sum(span)
        labels.append(skeleton_chars * 2 >= len(span))
    if cursor != len(text):
        raise RuntimeError("label cursor did not finish the target")
    return labels, text, pieces


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def windows_for(cache: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blob = torch.load(cache, map_location="cpu", weights_only=False)
    windows = make_swe_windows(blob["rows"], 2048, 512, 256, 1)
    by_id = {row["sample_id"]: row for row in rows}
    if [window["id"] for window in windows] != [row["sample_id"] for row in rows]:
        raise RuntimeError(f"{cache.name} windows do not match the published row order")
    for window in windows:
        row = by_id[window["id"]]
        if int(window["y"].numel()) != int(row["lengths"]["y"]):
            raise RuntimeError(f"{window['id']} target length drifted")
        if int(window["r"].numel()) != 512 or int(window["h"].numel()) != 2048:
            raise RuntimeError(f"{window['id']} is not the H=2048 R=512 window")
    return windows


def class_means(values: torch.Tensor, skeleton: list[bool]) -> dict[str, float | None]:
    if int(values.numel()) != len(skeleton):
        raise RuntimeError(f"nll length {int(values.numel())} != labels {len(skeleton)}")
    out: dict[str, float | None] = {}
    for name, wanted in (("skeleton", True), ("content", False), ("all", None)):
        if wanted is None:
            picked = values
        else:
            index = [pos for pos, flag in enumerate(skeleton) if flag is wanted]
            if not index:
                out[name] = None
                out[f"n_{name}"] = 0
                continue
            picked = values[index]
        out[name] = float(picked.mean())
        out[f"n_{name}"] = int(picked.numel())
    return out


def pack_record(sample_id: str, labels: list[bool], arms: dict[str, torch.Tensor], published: dict[str, float]) -> dict[str, Any]:
    per_arm = {name: class_means(tensor, labels) for name, tensor in arms.items()}
    record: dict[str, Any] = {
        "sample_id": sample_id,
        "n_tokens": len(labels),
        "n_skeleton": sum(labels),
        "n_content": len(labels) - sum(labels),
        "arms": per_arm,
    }
    for name, key in (("recent", "RecentOnly"), ("gold", "GoldMemory"), ("mismatch", "MismatchMemory")):
        got = per_arm[name]["all"]
        ref = float(published[key])
        record.setdefault("published_gap", {})[name] = abs(got - ref)
    return record


def ac_token_nll(auditor: Auditor, context: torch.Tensor, target: torch.Tensor, softprompt: torch.Tensor | None) -> torch.Tensor:
    context_len = int(context.numel())
    target_len = int(target.numel())
    soft_len = 0 if softprompt is None else int(softprompt.size(1))
    eval_ids = torch.cat([context.view(1, -1), target.view(1, -1)], dim=1).to(auditor.device)
    soft = None if softprompt is None else softprompt.to(device=auditor.device, dtype=auditor.model.dtype)
    with torch.inference_mode():
        out = auditor.model(
            input_ids=eval_ids,
            softprompt=soft,
            output_softprompt=False,
            use_cache=False,
        )
    start, end = target_logit_bounds(context_len, target_len)
    taken = out.logits[:, start:end, :]
    if soft_len and soft_len + context_len + target_len > 4096:
        raise RuntimeError("AutoCompressor eval length exceeds 4096")
    return per_token_nll(taken, target.view(1, -1).to(auditor.device)).detach().float().cpu()


def icae_token_nll(runtime: ICAERuntime, context: torch.Tensor, target: torch.Tensor, memory: torch.Tensor | None) -> torch.Tensor:
    set_lora(runtime.model, False)
    with torch.inference_mode():
        pieces = []
        soft_len = 0
        if memory is not None:
            soft = memory.to(device=runtime.device, dtype=runtime.model.dtype)
            pieces.append(soft)
            soft_len = int(soft.size(1))
        pieces.append(runtime.embed(context.view(1, -1)))
        pieces.append(runtime.embed(target.view(1, -1)))
        embeds = torch.cat(pieces, dim=1)
        logits = runtime.model(inputs_embeds=embeds, use_cache=False).logits
    context_len = soft_len + int(context.numel())
    start, end = target_logit_bounds(context_len, int(target.numel()))
    taken = logits[:, start:end, :]
    return per_token_nll(taken, target.view(1, -1).to(runtime.device)).detach().float().cpu()


def load_memories(path: Path) -> dict[str, torch.Tensor]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if len(blob["ids"]) != len(blob["memories"]):
        raise RuntimeError(f"{path} ids and memories differ in length")
    return {str(sample_id): tensor for sample_id, tensor in zip(blob["ids"], blob["memories"])}


def score_ac(out_dir: Path) -> None:
    rows = load_rows(AC_DIR / "rows_swe_1a_r512.jsonl")
    windows = windows_for(AC_DIR / "swe_val_llama_tokens.pt", rows)
    memories = load_memories(AC_DIR / "memories_swe_1a_r512.pt")
    missing = [
        row["partner_sample_id"]
        for row in rows
        if row["sample_id"] not in memories or row["partner_sample_id"] not in memories
    ]
    if missing:
        raise RuntimeError(f"AutoCompressor is missing {len(missing)} memories, first {missing[:3]}")
    prose = load_memories(AC_DIR / "memories_compact_s1_r512.pt")
    prose_ids = list(prose)
    order = list(range(len(prose_ids)))
    random.Random(43).shuffle(order)
    prose_ids = [prose_ids[index] for index in order]
    model, tokenizer, device = load_model(MODEL_DIR, SOURCE_DIR)
    auditor = Auditor(model, device)
    records = []
    max_gap = 0.0
    for index, window in enumerate(windows):
        row = rows[index]
        gold = memories[window["id"]]
        mismatch = memories[row["partner_sample_id"]]
        cross = prose[prose_ids[index % len(prose_ids)]]
        zero = torch.zeros_like(gold)
        arms = {
            "recent": ac_token_nll(auditor, window["r"], window["y"], None),
            "gold": ac_token_nll(auditor, window["r"], window["y"], gold),
            "mismatch": ac_token_nll(auditor, window["r"], window["y"], mismatch),
            "cross": ac_token_nll(auditor, window["r"], window["y"], cross),
            "zero": ac_token_nll(auditor, window["r"], window["y"], zero),
        }
        labels, _text, _pieces = label_ids(tokenizer, window["y"].tolist())
        record = pack_record(window["id"], labels, arms, row["nll"])
        record["cross_donor"] = prose_ids[index % len(prose_ids)]
        record["partner_sample_id"] = row["partner_sample_id"]
        gap = max(record["published_gap"].values())
        max_gap = max(max_gap, gap)
        records.append(record)
        if index % 20 == 0:
            print(json.dumps({"event": "ac", "done": index + 1, "n": len(windows), "max_gap": max_gap}), flush=True)
    payload = {
        "model": "autocompressor",
        "setting": "swe_h2048_r512",
        "n": len(records),
        "max_abs_gap_vs_published_mean": max_gap,
        "prose_permutation_seed": 43,
        "n_prose_donors": len(prose_ids),
        "records": records,
    }
    write_json(out_dir / "ac_tokens.json", payload)
    if max_gap > 5e-3:
        raise RuntimeError(f"AutoCompressor per-token mean drifted from the published NLL by {max_gap}")


def score_icae(out_dir: Path) -> None:
    rows = load_rows(ICAE_DIR / "rows_swe_1a_r512.jsonl")
    windows = windows_for(ICAE_DIR / "swe_val_mistral_tokens.pt", rows)
    memories = load_memories(ICAE_DIR / "memories_swe_1a_r512.pt")
    missing = [
        row["partner_sample_id"]
        for row in rows
        if row["sample_id"] not in memories or row["partner_sample_id"] not in memories
    ]
    if missing:
        raise RuntimeError(f"ICAE is missing {len(missing)} memories, first {missing[:3]}")
    runtime, tokenizer = load_runtime(CHECKPOINTS["pretrained"])
    records = []
    max_gap = 0.0
    for index, window in enumerate(windows):
        row = rows[index]
        arms = {
            "recent": icae_token_nll(runtime, window["r"], window["y"], None),
            "gold": icae_token_nll(runtime, window["r"], window["y"], memories[window["id"]]),
            "mismatch": icae_token_nll(runtime, window["r"], window["y"], memories[row["partner_sample_id"]]),
        }
        labels, _text, _pieces = label_ids(tokenizer, window["y"].tolist())
        record = pack_record(window["id"], labels, arms, row["nll"])
        gap = max(record["published_gap"].values())
        max_gap = max(max_gap, gap)
        records.append(record)
        if index % 20 == 0:
            print(json.dumps({"event": "icae", "done": index + 1, "n": len(windows), "max_gap": max_gap}), flush=True)
    payload = {
        "model": "icae_pretrained",
        "setting": "swe_h2048_r512",
        "n": len(records),
        "max_abs_gap_vs_published_mean": max_gap,
        "records": records,
    }
    write_json(out_dir / "icae_tokens.json", payload)
    if max_gap > 5e-3:
        raise RuntimeError(f"ICAE per-token mean drifted from the published NLL by {max_gap}")


def _delta(records: list[dict[str, Any]], kind: str, left: str, right: str) -> list[float]:
    values = []
    for record in records:
        a = record["arms"][left][kind]
        b = record["arms"][right][kind]
        if a is None or b is None:
            continue
        values.append(float(a) - float(b))
    return values


def summarize_split(records: list[dict[str, Any]], model: str) -> dict[str, Any]:
    rows = []
    usable = [
        record
        for record in records
        if record["n_skeleton"] > 0 and record["n_content"] > 0
    ]
    for kind in ("skeleton", "content"):
        total = _delta(usable, kind, "recent", "gold")
        calib = _delta(usable, kind, "recent", "mismatch")
        content = _delta(usable, kind, "mismatch", "gold")
        rows.append(
            {
                "model": model,
                "token_type": kind,
                "n": len(usable),
                "delta_total": paired_bootstrap_ci(total),
                "delta_calib": paired_bootstrap_ci(calib),
                "delta_content": paired_bootstrap_ci(content),
                "share_calib": bootstrap_ratio(calib, total),
            }
        )
    skel = _delta(usable, "skeleton", "recent", "mismatch")
    cont = _delta(usable, "content", "recent", "mismatch")
    paired = [a - b for a, b in zip(skel, cont)]
    return {
        "model": model,
        "n_scored": len(records),
        "n_both_classes": len(usable),
        "mean_skeleton_fraction": sum(record["n_skeleton"] / record["n_tokens"] for record in records) / len(records),
        "rows": rows,
        "calib_skeleton_minus_content": paired_bootstrap_ci(paired),
    }


def summarize_cross(records: list[dict[str, Any]]) -> dict[str, Any]:
    specs = (
        ("same_domain", "mismatch"),
        ("cross_domain", "cross"),
        ("zero", "zero"),
    )
    rows = []
    same_calib = _delta(records, "all", "recent", "mismatch")
    for name, arm in specs:
        calib = _delta(records, "all", "recent", arm)
        content = _delta(records, "all", arm, "gold")
        rows.append(
            {
                "control": name,
                "n": len(records),
                "delta_calib": paired_bootstrap_ci(calib),
                "delta_content": paired_bootstrap_ci(content),
                "ratio_to_same_domain_calib": bootstrap_ratio(calib, same_calib),
            }
        )
    cross = _delta(records, "all", "recent", "cross")
    zero = _delta(records, "all", "recent", "zero")
    return {
        "n": len(records),
        "rows": rows,
        "same_minus_cross_calib": paired_bootstrap_ci([a - b for a, b in zip(same_calib, cross)]),
        "zero_calib": paired_bootstrap_ci(zero),
    }


def summarize(out_dir: Path) -> None:
    ac = json.loads((out_dir / "ac_tokens.json").read_text(encoding="utf-8"))
    icae = json.loads((out_dir / "icae_tokens.json").read_text(encoding="utf-8"))
    summary = {
        "definition": {
            "delta_total": "mean_s (mean NLL_Recent on class) - mean_s (mean NLL_Gold on class)",
            "delta_calib": "mean_s (mean NLL_Recent on class) - mean_s (mean NLL_Mismatch on class)",
            "delta_content": "mean_s (mean NLL_Mismatch on class) - mean_s (mean NLL_Gold on class)",
            "bootstrap": "10000 paired resamples of samples, seed 42, percentile 2.5/97.5",
            "n_note": "Published H=2048 R=512 cells are N=200 for AutoCompressor and N=197 for ICAE, not 256.",
        },
        "experiment_a": {
            "autocompressor": summarize_split(ac["records"], "AutoCompressor"),
            "icae_pretrained": summarize_split(icae["records"], "ICAE pretrained"),
            "published_gap": {
                "autocompressor": ac["max_abs_gap_vs_published_mean"],
                "icae_pretrained": icae["max_abs_gap_vs_published_mean"],
            },
        },
        "experiment_b": summarize_cross(ac["records"]),
    }
    write_json(out_dir / "summary.json", summary)
    print(json.dumps({"event": "summary", "path": str(out_dir / "summary.json")}), flush=True)


def label_preview() -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    blob = torch.load(AC_DIR / "swe_val_llama_tokens.pt", map_location="cpu", weights_only=False)
    windows = make_swe_windows(blob["rows"], 2048, 512, 256, 1)
    fractions = []
    for index, window in enumerate(windows):
        labels, text, pieces = label_ids(tokenizer, window["y"].tolist())
        fractions.append(sum(labels) / len(labels))
        if index >= 10:
            continue
        print(f"\n==== {index} {window['id']} skeleton {sum(labels)}/{len(labels)}")
        shown = []
        for flag, piece in zip(labels, pieces):
            mark = "S" if flag else "C"
            shown.append(f"[{mark}]{piece}")
        print("".join(shown)[:1800])
    print(
        json.dumps(
            {
                "n": len(windows),
                "skeleton_fraction_mean": sum(fractions) / len(fractions),
                "skeleton_fraction_min": min(fractions),
                "skeleton_fraction_max": max(fractions),
            }
        )
    )


def del_cuda() -> None:
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("label", "score-ac", "score-icae", "score-all", "summarize"))
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    if args.command == "label":
        label_preview()
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.command in ("score-ac", "score-all"):
        score_ac(args.output_dir)
        del_cuda()
    if args.command in ("score-icae", "score-all"):
        score_icae(args.output_dir)
        del_cuda()
    if args.command in ("summarize", "score-all"):
        summarize(args.output_dir)


if __name__ == "__main__":
    main()
