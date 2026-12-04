#!/usr/bin/env python3
"""Mismatch audit of AutoCompressor-Llama-2-7b-6k.

Pure inference. For each sample the evicted history H is compressed to a
soft prefix M. The target continuation Y is then scored under five conditions:

  FullContext      NLL(Y | H, R)          raw tokens, no soft prefix
  RecentOnly       NLL(Y | R)             no memory floor
  GoldMemory       NLL(Y | M_i, R)        this sample's own summary
  MismatchMemory   NLL(Y | M_j, R)        a different document's summary
  MeanMemory       NLL(Y | mean_k M_k, R) the eval-set mean summary

Apparent gain decomposes as

  delta_total      = NLL(RecentOnly) - NLL(GoldMemory)
  delta_calib      = NLL(RecentOnly) - NLL(MismatchMemory)
  delta_content    = NLL(MismatchMemory) - NLL(GoldMemory)
  delta_total      = delta_calib + delta_content

so delta_calib is the soft-prefix calibration benefit of a wrong summary
and delta_content is the part that is actually bound to this instance.

The test split is never scored. Compact-Bench confirm sessions are never
parsed. LoCoMo uses only the validation conversations from the frozen
6/2/2 sample-id split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from threading import Thread
from typing import Any, Sequence

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_metrics import paired_bootstrap_ci

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
MODEL_DIR = Path(f"{MOC_ROOT}/compressors/AutoCompressor-Llama-2-7b-6k")
SOURCE_DIR = Path(f"{MOC_ROOT}/compressors/AutoCompressors-main")
MINICPM_DIR = Path(
    f"{MOC_ROOT}/omni-agent-memory/models/"
    "MiniCPM5-2.6B-step50-hf.chat_template_v1.2.0"
)
SWE_CACHE = Path(
    f"{MOC_ROOT}/omni-agent-memory/outputs/"
    "qformer_drift/exp1b_v2_16k_s500/samples_v4.pt"
)
COMPACT_PATH = Path(
    f"{MOC_ROOT}/omni-agent-memory/loop_memory/data/compact_bench/raw/e2/sessions.jsonl"
)
LOCOMO_PATH = Path(f"{MOC_ROOT}/locomo10.json")
LOCOMO_VAL_IDS = Path(
    f"{MOC_ROOT}/omni-agent-memory/loop_memory/locomo_oracle_reader_v1/validation.jsonl"
)
MAX_POSITION = 4096
SUMMARY_LENGTH = 50
MAX_SEGMENT = 2048
N_BOOT = 10000
BOOT_SEED = 42


def even_segments(n_tokens: int, n_segments: int, max_segment: int = MAX_SEGMENT) -> list[int]:
    """Split ``n_tokens`` into ``n_segments`` non-empty pieces of size <= max_segment.

    Remainder tokens go to the later pieces, which sit closer to the recent window.
    """
    if n_segments < 1:
        raise ValueError("n_segments must be positive")
    if n_tokens < n_segments:
        raise ValueError(f"need at least {n_segments} tokens, got {n_tokens}")
    base, rem = divmod(n_tokens, n_segments)
    lengths = [base] * n_segments
    for offset in range(rem):
        lengths[n_segments - 1 - offset] += 1
    if any(piece < 1 or piece > max_segment for piece in lengths):
        raise ValueError(f"segment lengths {lengths} violate 1..{max_segment}")
    if sum(lengths) != n_tokens:
        raise ValueError("segment lengths do not cover the history")
    return lengths


def choose_partner(index: int, identities: Sequence[str]) -> int | None:
    """Deterministic mismatch partner. Start at i+1 and walk until the document differs."""
    width = len(identities)
    if width < 2:
        return None
    for shift in range(1, width):
        partner = (index + shift) % width
        if identities[partner] != identities[index]:
            return partner
    return None


def target_logit_bounds(context_len: int, target_len: int) -> tuple[int, int]:
    """Logits at [context-1, context+target-1) predict the target tokens."""
    if context_len < 1 or target_len < 1:
        raise ValueError("context and target must be non-empty")
    return context_len - 1, context_len + target_len - 1


def per_token_nll(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
    """Token NLLs from fp32 logits. ``logits`` is [1, T, V], ``target_ids`` is [1, T]."""
    flat_logits = logits.float().reshape(-1, logits.size(-1))
    flat_target = target_ids.reshape(-1)
    return F.cross_entropy(flat_logits, flat_target, reduction="none")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _ci_bounds(samples: list[float], alpha: float = 0.05) -> tuple[float, float]:
    ordered = sorted(samples)
    n_boot = len(ordered)
    low = int((alpha / 2) * (n_boot - 1))
    high = int((1 - alpha / 2) * (n_boot - 1))
    return ordered[low], ordered[high]


def bootstrap_ratio(numerator: Sequence[float], denominator: Sequence[float], n_boot: int = N_BOOT) -> dict[str, Any]:
    """Percentile CI of the ratio of paired means. Same index rule as paired_bootstrap_ci."""
    num = [float(item) for item in numerator]
    den = [float(item) for item in denominator]
    if len(num) != len(den) or not num:
        return {"n": len(num), "mean": None, "ci_low": None, "ci_high": None, "excludes_zero": False}
    den_sum = sum(den)
    point = None if den_sum == 0.0 else sum(num) / den_sum
    if len(num) == 1:
        return {
            "n": 1,
            "mean": point,
            "ci_low": point,
            "ci_high": point,
            "excludes_zero": bool(point is not None and point != 0.0),
        }
    rng = random.Random(BOOT_SEED)
    width = len(num)
    ratios: list[float] = []
    for _ in range(n_boot):
        num_draw = 0.0
        den_draw = 0.0
        for _index in range(width):
            pick = rng.randrange(width)
            num_draw += num[pick]
            den_draw += den[pick]
        if den_draw != 0.0:
            ratios.append(num_draw / den_draw)
    if not ratios or point is None:
        return {"n": width, "mean": point, "ci_low": None, "ci_high": None, "excludes_zero": False, "n_defined": len(ratios)}
    low, high = _ci_bounds(ratios)
    return {
        "n": width,
        "mean": point,
        "ci_low": low,
        "ci_high": high,
        "excludes_zero": bool(low > 0.0 or high < 0.0),
        "n_defined": len(ratios),
    }


def decompose(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Orthogonal decomposition on the macro-average of per-sample token NLLs."""
    usable = []
    for row in rows:
        nll = row["nll"]
        if any(nll.get(name) is None for name in ("RecentOnly", "GoldMemory", "MismatchMemory", "MeanMemory")):
            continue
        usable.append(row)
    if not usable:
        return {"n": 0}

    def column(name: str) -> list[float]:
        return [float(row["nll"][name]) for row in usable]

    recent = column("RecentOnly")
    gold = column("GoldMemory")
    mismatch = column("MismatchMemory")
    mean_arm = column("MeanMemory")
    full = [row["nll"].get("FullContext") for row in usable]
    full_values = [float(item) for item in full if item is not None]
    total = [r - g for r, g in zip(recent, gold)]
    calib = [r - m for r, m in zip(recent, mismatch)]
    content = [m - g for m, g in zip(mismatch, gold)]
    mean_calib = [r - m for r, m in zip(recent, mean_arm)]
    # Algebraic identity of the sums, not of each ratio.
    identity_gap = max(abs((c + k) - t) for c, k, t in zip(calib, content, total))
    summary = {
        "n": len(usable),
        "n_full_context": len(full_values),
        "nll": {
            "FullContext": None if not full_values else sum(full_values) / len(full_values),
            "RecentOnly": sum(recent) / len(recent),
            "GoldMemory": sum(gold) / len(gold),
            "MismatchMemory": sum(mismatch) / len(mismatch),
            "MeanMemory": sum(mean_arm) / len(mean_arm),
        },
        "delta_total": paired_bootstrap_ci(total),
        "delta_calib": paired_bootstrap_ci(calib),
        "delta_mean_calib": paired_bootstrap_ci(mean_calib),
        "delta_content": paired_bootstrap_ci(content),
        "share_calib": bootstrap_ratio(calib, total),
        "share_content": bootstrap_ratio(content, total),
        "identity_max_abs_gap": identity_gap,
        "n_gold_better_than_mismatch": sum(g < m for g, m in zip(gold, mismatch)),
        "n_gold_better_than_recent": sum(g < r for g, r in zip(gold, recent)),
    }
    summary["verdict"] = calibration_verdict(summary)
    return summary


def calibration_verdict(summary: dict[str, Any]) -> dict[str, Any]:
    """Describe whether the apparent gain is calibration rather than instance content.

    The label is a summary of the pre-registered decomposition, not a second test.
    ``calibration_dominant`` requires a positive total gain whose content component
    is either compatible with zero or carries less than a quarter of the gain,
    while the mismatched soft prefix carries more than half.
    """
    total = summary.get("delta_total") or {}
    content = summary.get("delta_content") or {}
    share_c = summary.get("share_content") or {}
    share_k = summary.get("share_calib") or {}
    total_mean = total.get("mean")
    content_mean = content.get("mean")
    gain = bool(total.get("excludes_zero") and total_mean is not None and float(total_mean) > 0.0)
    content_ci_crosses_zero = not bool(content.get("excludes_zero"))
    share_content = share_c.get("mean")
    share_calib = share_k.get("mean")
    small_content = share_content is not None and float(share_content) < 0.25
    large_calib = share_calib is not None and float(share_calib) > 0.50
    content_bound = bool(
        content.get("excludes_zero")
        and content_mean is not None
        and float(content_mean) > 0.0
        and share_content is not None
        and float(share_content) >= 0.50
    )
    if not gain:
        label = "no_apparent_gain"
    elif content_bound and not (content_ci_crosses_zero or small_content):
        label = "content_dominant"
    elif (content_ci_crosses_zero or small_content) and large_calib:
        label = "calibration_dominant"
    else:
        label = "mixed"
    return {
        "label": label,
        "apparent_gain": gain,
        "content_ci_includes_zero": content_ci_crosses_zero,
        "supports_soft_prefix_calibration_confound": label == "calibration_dominant",
    }


def mean_softprompt(memories: list[torch.Tensor], windows: list[dict[str, Any]]) -> torch.Tensor:
    """Sample-mean summary. Repeated memory keys are weighted by how often they occur."""
    from collections import Counter

    counts = Counter(str(window.get("memory_key", window["id"])) for window in windows)
    buckets: dict[str, torch.Tensor] = {}
    for memory, window in zip(memories, windows):
        key = str(window.get("memory_key", window["id"]))
        buckets.setdefault(key, memory.float())
    total = 0
    accumulator = None
    for key, tensor in buckets.items():
        weight = counts[key]
        accumulator = tensor * weight if accumulator is None else accumulator + tensor * weight
        total += weight
    if accumulator is None or total == 0:
        raise RuntimeError("no memories to average")
    return (accumulator / total).to(dtype=torch.bfloat16)


def geometry_for_windows(memories: list[torch.Tensor], windows: list[dict[str, Any]]) -> dict[str, Any]:
    """Cosine over unique summaries. Repeated question copies are not stacked."""
    from collections import Counter

    chosen: dict[str, tuple[torch.Tensor, str]] = {}
    for memory, window in zip(memories, windows):
        key = str(window.get("memory_key", window["id"]))
        chosen.setdefault(key, (memory, str(window["group_id"])))
    stats = representation_stats(
        [item[0] for item in chosen.values()],
        [item[1] for item in chosen.values()],
    )
    counts = Counter(str(window.get("memory_key", window["id"])) for window in windows)
    stats["n_samples"] = len(windows)
    stats["n_unique_memories"] = len(chosen)
    if any(count > 1 for count in counts.values()):
        stats["memory_key_counts"] = dict(counts)
    if len(chosen) == 2 and len(windows) > 2:
        keys = list(chosen)
        left = chosen[keys[0]][0].float().reshape(-1)
        right = chosen[keys[1]][0].float().reshape(-1)
        cosine = float(F.cosine_similarity(left, right, dim=0))
        n1, n2 = counts[keys[0]], counts[keys[1]]
        n = n1 + n2
        within = n1 * (n1 - 1) + n2 * (n2 - 1)
        across = 2 * n1 * n2
        stats["cosine_unique_pair"] = cosine
        stats["cosine_sample_weighted_offdiag"] = (within * 1.0 + across * cosine) / (n * (n - 1))
    return stats


def representation_stats(memories: list[torch.Tensor], groups: Sequence[str]) -> dict[str, Any]:
    """Flattened cosine geometry of the soft prefixes."""
    if len(memories) < 2:
        return {"n": len(memories)}
    flat = torch.stack([item.float().reshape(-1) for item in memories])
    norms = flat.norm(dim=1)
    safe = norms.clamp_min(1e-8)
    gram = (flat / safe.unsqueeze(1)) @ (flat / safe.unsqueeze(1)).t()
    n = gram.size(0)
    eye = torch.eye(n, dtype=torch.bool)
    off = ~eye
    group_ids = list(groups)
    same = torch.tensor(
        [[group_ids[i] == group_ids[j] for j in range(n)] for i in range(n)],
        dtype=torch.bool,
    )
    same = same & off
    cross = (~same) & off

    def masked_mean(mask: torch.Tensor) -> float | None:
        if int(mask.sum()) == 0:
            return None
        return float(gram[mask].mean())

    return {
        "n": n,
        "soft_len": int(memories[0].shape[-2] if memories[0].dim() == 3 else memories[0].shape[0]),
        "hidden": int(memories[0].shape[-1]),
        "cosine_offdiag_mean": masked_mean(off),
        "cosine_within_group_mean": masked_mean(same),
        "cosine_across_group_mean": masked_mean(cross),
        "norm_l2": {
            "mean": float(norms.mean()),
            "std": float(norms.std(unbiased=False)),
            "min": float(norms.min()),
            "max": float(norms.max()),
        },
    }


def normalize_text(text: str) -> str:
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def answer_contains(prediction: str, answer: str) -> bool:
    pred = normalize_text(prediction)
    target = normalize_text(answer)
    return bool(pred) and bool(target) and target in pred


def token_f1(prediction: str, answer: str) -> float:
    pred = normalize_text(prediction).split()
    gold = normalize_text(answer).split()
    if not pred or not gold:
        return 0.0
    from collections import Counter

    overlap = sum((Counter(pred) & Counter(gold)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def slice_aligned_window(span: torch.Tensor, history: int, recent: int, target: int, recent_max: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cut H/R/Y out of a span of length history + recent_max + target, keeping Y fixed."""
    need = history + recent_max + target
    if span.numel() != need:
        raise ValueError(f"span {span.numel()} != {need}")
    if not 1 <= recent <= recent_max:
        raise ValueError("recent length out of range")
    y_ids = span[-target:]
    r_ids = span[-(target + recent) : -target]
    h_ids = span[-(target + recent + history) : -(target + recent)]
    if h_ids.numel() != history or r_ids.numel() != recent or y_ids.numel() != target:
        raise ValueError("aligned window sliced to the wrong lengths")
    return h_ids, r_ids, y_ids


def round_robin_spans(documents: list[tuple[str, torch.Tensor]], need: int, stride: int, limit: int) -> list[tuple[str, torch.Tensor]]:
    """Disjoint spans, taking turns across documents so one long file cannot fill the eval set."""
    buckets: list[list[torch.Tensor]] = []
    for _doc_id, tokens in documents:
        spans = []
        start = 0
        while start + need <= int(tokens.numel()):
            spans.append(tokens[start : start + need])
            start += stride
        buckets.append(spans)
    cursors = [0] * len(buckets)
    chosen: list[tuple[str, torch.Tensor]] = []
    while len(chosen) < limit:
        progressed = False
        for index, (doc_id, _tokens) in enumerate(documents):
            cursor = cursors[index]
            if cursor >= len(buckets[index]):
                continue
            chosen.append((doc_id, buckets[index][cursor]))
            cursors[index] = cursor + 1
            progressed = True
            if len(chosen) >= limit:
                break
        if not progressed:
            break
    return chosen


def compact_dev_ids(path: Path, dev_size: int = 40) -> list[str]:
    """Hash-sort sample ids. Only the id field is read, so confirm histories stay unparsed."""
    found: list[tuple[str, str]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            match = re.search(r'"sample_id"\s*:\s*"([^"]+)"', line)
            if match is None:
                raise ValueError("compact-bench row has no sample_id")
            sample_id = match.group(1)
            found.append((hashlib.sha256(sample_id.encode()).hexdigest(), sample_id))
    found.sort()
    if len(found) < dev_size + 1:
        raise ValueError(f"expected more than {dev_size} compact-bench sessions, got {len(found)}")
    return [sample_id for _digest, sample_id in found[:dev_size]]


def load_compact_dev_text(path: Path, tokenizer, dev_size: int = 40) -> list[dict[str, Any]]:
    dev_ids = compact_dev_ids(path, dev_size)
    wanted = set(dev_ids)
    docs = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            match = re.search(r'"sample_id"\s*:\s*"([^"]+)"', line)
            if match is None or match.group(1) not in wanted:
                continue
            row = json.loads(line)
            if row.get("sample_id") not in wanted:
                continue
            pieces = []
            kept_chars = 0
            total_chars = 0
            for message in row.get("H", []):
                content = message.get("content")
                if not isinstance(content, str):
                    continue
                total_chars += len(content)
                if message.get("role") not in {"user", "assistant", "system"}:
                    continue
                text = content.strip()
                if not text:
                    continue
                kept_chars += len(text)
                pieces.append(f"{message.get('role')}: {text}")
            rendered = "\n\n".join(pieces)
            ids = tokenizer(
                rendered, add_special_tokens=False, truncation=False, return_tensors="pt"
            ).input_ids[0]
            docs.append(
                {
                    "sample_id": row["sample_id"],
                    "ids": ids,
                    "kept_chars": kept_chars,
                    "total_chars": total_chars,
                }
            )
    by_id = {row["sample_id"]: row for row in docs}
    ordered = [by_id[sample_id] for sample_id in dev_ids if sample_id in by_id]
    if len(ordered) != dev_size:
        raise RuntimeError(f"parsed {len(ordered)} dev sessions, expected {dev_size}")
    return ordered


def locomo_validation_ids(source: Path, val_manifest: Path) -> list[str]:
    data = json.loads(source.read_text(encoding="utf-8"))
    ordered = sorted({str(item["sample_id"]) for item in data})
    if len(ordered) != 10:
        raise RuntimeError(f"expected 10 LoCoMo conversations, got {len(ordered)}")
    assigned = ordered[6:8]
    manifest = set()
    with val_manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                manifest.add(json.loads(line)["sample_id"])
    if set(assigned) != manifest:
        raise RuntimeError(f"validation split {assigned} does not match manifest {sorted(manifest)}")
    if set(assigned) & set(ordered[8:]):
        raise RuntimeError("validation ids overlap the test split")
    return assigned


def render_locomo_dialogue(conversation: dict[str, Any]) -> str:
    sessions = []
    for key, value in conversation.items():
        match = re.fullmatch(r"session_(\d+)", key)
        if match and isinstance(value, list):
            sessions.append((int(match.group(1)), value))
    sessions.sort()
    lines: list[str] = []
    for number, turns in sessions:
        date = str(conversation.get(f"session_{number}_date_time", "") or "")
        lines.append(f"Session {number} ({date})" if date else f"Session {number}")
        for turn in turns:
            speaker = str(turn.get("speaker", ""))
            text = str(turn.get("text", ""))
            lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def load_locomo_validation(source: Path, val_manifest: Path, tokenizer) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (dialogues, qa). Test conversations are not rendered."""
    val_ids = locomo_validation_ids(source, val_manifest)
    allowed = set(val_ids)
    data = json.loads(source.read_text(encoding="utf-8"))
    dialogues = []
    questions = []
    for item in data:
        sample_id = str(item["sample_id"])
        if sample_id not in allowed:
            continue
        rendered = render_locomo_dialogue(item["conversation"])
        ids = tokenizer(
            rendered, add_special_tokens=False, truncation=False, return_tensors="pt"
        ).input_ids[0]
        dialogues.append({"sample_id": sample_id, "ids": ids, "chars": len(rendered)})
        for qa_index, qa in enumerate(item.get("qa", [])):
            answer = qa.get("answer")
            question = qa.get("question")
            if not isinstance(answer, str) or not answer.strip():
                continue
            if not isinstance(question, str) or not question.strip():
                continue
            questions.append(
                {
                    "sample_id": f"{sample_id}:qa:{qa_index:04d}",
                    "group_id": sample_id,
                    "question": question.strip(),
                    "answer": answer.strip(),
                    "category": qa.get("category"),
                }
            )
    if {row["sample_id"] for row in dialogues} != allowed:
        raise RuntimeError("failed to render every validation conversation")
    return dialogues, questions


def load_swe_val(cache: Path, minicpm, llama, cache_out: Path) -> list[dict[str, Any]]:
    if cache_out.is_file():
        payload = torch.load(cache_out, map_location="cpu", weights_only=False)
        if payload.get("split") != "val":
            raise RuntimeError("recoded cache is not the validation split")
        return payload["rows"]
    blob = torch.load(cache, map_location="cpu", weights_only=False)
    if "test" not in blob["samples"] or "val" not in blob["samples"]:
        raise RuntimeError("cache is missing the expected splits")
    val_rows = list(blob["samples"]["val"])
    # Drop the other splits before any per-sample work. They are not scored.
    del blob["samples"]["train"]
    del blob["samples"]["test"]
    if len(val_rows) != 256:
        raise RuntimeError(f"expected 256 val samples, got {len(val_rows)}")
    recoded = []
    for index, row in enumerate(val_rows):
        if row.get("split") != "val":
            raise RuntimeError(f"row {index} is split {row.get('split')}")

        def recode(ids: torch.Tensor) -> torch.Tensor:
            text = minicpm.decode(ids.tolist(), skip_special_tokens=False)
            return llama(
                text, add_special_tokens=False, truncation=False, return_tensors="pt"
            ).input_ids[0]

        recoded.append(
            {
                "sample_id": str(row["sample_id"]),
                "instance_id": str(row.get("instance_id")),
                "old_ids": recode(row["old_ids"]),
                "recent_ids": recode(row["recent_ids"]),
                "target_ids": recode(row["target_ids"]),
                "source_tokens": {
                    "old": int(row["old_ids"].numel()),
                    "recent": int(row["recent_ids"].numel()),
                    "target": int(row["target_ids"].numel()),
                },
            }
        )
        if index % 32 == 0:
            print(f"recoded swe val {index + 1}/{len(val_rows)}", flush=True)
    cache_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"split": "val", "rows": recoded}, cache_out)
    return recoded


def make_swe_windows(rows: list[dict[str, Any]], history: int, recent: int, target: int, n_segments: int) -> list[dict[str, Any]]:
    windows = []
    for row in rows:
        y_ids = row["target_ids"][:target]
        r_ids = row["recent_ids"][-recent:]
        h_ids = row["old_ids"][-history:]
        if int(y_ids.numel()) < 1 or int(r_ids.numel()) != recent or int(h_ids.numel()) != history:
            continue
        try:
            segments = even_segments(history, n_segments)
        except ValueError:
            continue
        windows.append(
            {
                "id": row["sample_id"],
                "group_id": row["instance_id"],
                "h": h_ids.contiguous(),
                "r": r_ids.contiguous(),
                "y": y_ids.contiguous(),
                "n_segments": n_segments,
                "segments": segments,
                "source_tokens": row["source_tokens"],
            }
        )
    return windows


class Auditor:
    def __init__(self, model, device: torch.device):
        self.model = model
        self.device = device
        self.eos_id = int(model.config.eos_token_id)

    def compress(self, history: torch.Tensor, segments: list[int]) -> torch.Tensor:
        if sum(segments) != int(history.numel()):
            raise ValueError("segments do not cover history")
        input_ids = history.view(1, -1).to(self.device)
        with torch.inference_mode():
            out = self.model(
                input_ids=input_ids,
                segment_lengths=segments,
                output_softprompt=True,
                use_cache=False,
            )
        soft = out.softprompt.detach()
        expected = SUMMARY_LENGTH * len(segments)
        if tuple(soft.shape) != (1, expected, self.model.config.hidden_size):
            raise RuntimeError(f"softprompt shape {tuple(soft.shape)} != (1, {expected}, hidden)")
        return soft

    def nll(self, context: torch.Tensor, target: torch.Tensor, softprompt: torch.Tensor | None) -> float:
        if int(context.numel()) < 1 or int(target.numel()) < 1:
            raise ValueError("empty context or target")
        context_len = int(context.numel())
        target_len = int(target.numel())
        soft_len = 0 if softprompt is None else int(softprompt.size(1))
        if soft_len + context_len + target_len > MAX_POSITION:
            raise ValueError(
                f"eval length {soft_len + context_len + target_len} exceeds {MAX_POSITION}"
            )
        eval_ids = torch.cat([context.view(1, -1), target.view(1, -1)], dim=1).to(self.device)
        soft = None if softprompt is None else softprompt.to(device=self.device, dtype=self.model.dtype)
        with torch.inference_mode():
            out = self.model(
                input_ids=eval_ids,
                softprompt=soft,
                output_softprompt=False,
                use_cache=False,
            )
        if int(out.logits.size(1)) != int(eval_ids.size(1)):
            raise RuntimeError(
                f"logits length {out.logits.size(1)} != eval length {eval_ids.size(1)}"
            )
        start, end = target_logit_bounds(context_len, target_len)
        taken = out.logits[:, start:end, :]
        if int(taken.size(1)) != target_len:
            raise RuntimeError("target logit slice has the wrong length")
        loss = F.cross_entropy(
            taken.float().reshape(-1, taken.size(-1)),
            target.view(1, -1).to(self.device).reshape(-1),
            reduction="mean",
        )
        return float(loss.detach())

    def greedy(self, prompt: torch.Tensor, softprompt: torch.Tensor | None, max_new: int) -> list[int]:
        cur = prompt.view(1, -1).to(self.device)
        soft = None if softprompt is None else softprompt.to(device=self.device, dtype=self.model.dtype)
        generated: list[int] = []
        with torch.inference_mode():
            for _ in range(max_new):
                soft_len = 0 if soft is None else int(soft.size(1))
                if soft_len + int(cur.size(1)) + 1 > MAX_POSITION:
                    break
                out = self.model(
                    input_ids=cur,
                    softprompt=soft,
                    output_softprompt=False,
                    use_cache=False,
                )
                nxt = int(out.logits[0, -1].float().argmax())
                if nxt == self.eos_id:
                    break
                generated.append(nxt)
                cur = torch.cat([cur, torch.tensor([[nxt]], device=self.device)], dim=1)
        return generated


def load_model(model_dir: Path, source_dir: Path):
    sys.path.insert(0, str(source_dir))
    from auto_compressor import LlamaAutoCompressorModel
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    try:
        model = LlamaAutoCompressorModel.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True
        )
    except Exception as exc:
        print(json.dumps({"event": "load_fallback", "error": str(exc)}), flush=True)
        model = LlamaAutoCompressorModel.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
    tokenizer.model_max_length = 10**9
    model.eval()
    device = torch.device("cuda")
    model.to(device)
    if int(model.config.summary_length) != SUMMARY_LENGTH:
        raise RuntimeError(f"summary_length {model.config.summary_length}")
    if not bool(model.config.accumulate_summary):
        raise RuntimeError("checkpoint is not the accumulating AutoCompressor")
    return model, tokenizer, device


def run_cpu_tests() -> None:
    lengths = even_segments(4096, 2)
    assert lengths == [2048, 2048]
    lengths = even_segments(2048, 3)
    assert lengths == [682, 683, 683]
    assert sum(even_segments(2048, 4)) == 2048
    try:
        even_segments(5000, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("over-long segments were accepted")

    ids = ["a", "a", "b", "a"]
    assert choose_partner(0, ids) == 2
    assert choose_partner(2, ids) == 3
    assert choose_partner(0, ["a"]) is None

    start, end = target_logit_bounds(5, 9)
    assert (start, end) == (4, 13)
    logits = torch.randn(1, 17, 11)
    whole = torch.randint(0, 11, (1, 17))
    reference = per_token_nll(logits[:, :-1, :], whole[:, 1:])
    h, r, t = 7, 5, 5
    start, end = target_logit_bounds(h + r, t)
    ours = per_token_nll(logits[:, start:end, :], whole[:, h + r : h + r + t])
    assert torch.equal(ours, reference[h + r - 1 : h + r - 1 + t])

    span = torch.arange(2048 + 512 + 256)
    h_ids, r_ids, y_ids = slice_aligned_window(span, 2048, 64, 256, 512)
    assert int(y_ids[0]) == 2048 + 512
    assert int(r_ids[0]) == 2048 + 512 - 64
    assert int(h_ids[-1]) == int(r_ids[0]) - 1
    assert h_ids.numel() == 2048 and r_ids.numel() == 64 and y_ids.numel() == 256

    total = [0.4, 0.4, 0.4]
    calib = [0.3, 0.3, 0.3]
    content = [0.1, 0.1, 0.1]
    ratio = bootstrap_ratio(calib, total, n_boot=200)
    assert abs(float(ratio["mean"]) - 0.75) < 1e-9
    assert answer_contains("The answer is obesity.", "Obesity")
    assert token_f1("bowling alley", "bowling") > 0.5
    assert not answer_contains("no idea", "bowling")

    dev = compact_dev_ids(COMPACT_PATH, 40)
    assert len(dev) == 40 and len(set(dev)) == 40
    # The 41st hash-sorted id is confirm and must not be in the dev list.
    all_ids = []
    with COMPACT_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            match = re.search(r'"sample_id"\s*:\s*"([^"]+)"', line)
            all_ids.append((hashlib.sha256(match.group(1).encode()).hexdigest(), match.group(1)))
    all_ids.sort()
    assert all_ids[40][1] not in set(dev)
    val_ids = locomo_validation_ids(LOCOMO_PATH, LOCOMO_VAL_IDS)
    assert val_ids == ["conv-47", "conv-48"]
    print("cpu tests passed", flush=True)


def run_gpu_tests(auditor: Auditor) -> dict[str, Any]:
    torch.manual_seed(0)
    h, r, t = 17, 5, 9
    ids = torch.randint(3, 1000, (h + r + t,), device="cpu")
    full = ids.view(1, -1).to(auditor.device)
    with torch.inference_mode():
        out = auditor.model(
            input_ids=full,
            segment_lengths=[h + r + t],
            output_softprompt=False,
            use_cache=False,
        )
    if int(out.logits.size(1)) != h + r + t:
        raise RuntimeError("full-context logits are not aligned with the input")
    logits = out.logits
    reference = per_token_nll(logits[:, :-1, :], full[:, 1:])
    start, end = target_logit_bounds(h + r, t)
    ours = per_token_nll(logits[:, start:end, :], full[:, h + r : h + r + t])
    if not torch.equal(ours, reference[h + r - 1 : h + r - 1 + t]):
        gap = (ours - reference[h + r - 1 : h + r - 1 + t]).abs().max()
        raise RuntimeError(f"target slice disagrees with the standard shift, max abs {float(gap)}")
    sliced_mean = float(ours.mean())
    manual = auditor.nll(ids[: h + r], ids[h + r :], None)
    if abs(manual - sliced_mean) > 1e-3:
        raise RuntimeError(f"nll() {manual} != slice mean {sliced_mean}")

    history = torch.randint(3, 1000, (96,))
    soft = auditor.compress(history, even_segments(96, 2))
    if tuple(soft.shape) != (1, 100, 4096):
        raise RuntimeError(f"unexpected softprompt {tuple(soft.shape)}")
    recent = torch.randint(3, 1000, (8,))
    target = torch.randint(3, 1000, (8,))
    gold = auditor.nll(recent, target, soft)
    bare = auditor.nll(recent, target, None)
    other = auditor.compress(torch.randint(3, 1000, (96,)), even_segments(96, 2))
    mismatched = auditor.nll(recent, target, other)
    if not all(map(lambda value: value == value and abs(value) < 100.0, (gold, bare, mismatched))):
        raise RuntimeError(f"non-finite nlls gold={gold} recent={bare} mismatch={mismatched}")
    report = {
        "passed": True,
        "full_context_nll": manual,
        "recent_nll": bare,
        "gold_nll": gold,
        "mismatch_nll": mismatched,
        "softprompt_shape": list(soft.shape),
    }
    print(json.dumps({"gpu_unit_test": report}), flush=True)
    return report


def score_windows(
    auditor: Auditor,
    windows: list[dict[str, Any]],
    *,
    task: str,
    setting: str,
    out_dir: Path,
    generate: bool,
    tokenizer,
    max_new: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    mem_path = out_dir / f"memories_{task}_{setting}.pt"
    row_path = out_dir / f"rows_{task}_{setting}.jsonl"
    groups = [str(item["group_id"]) for item in windows]
    if len(set(groups)) < 2:
        raise RuntimeError(f"{task}/{setting} needs summaries from at least two documents")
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
                unique[key] = auditor.compress(window["h"], window["segments"]).to("cpu")
                print(
                    json.dumps(
                        {
                            "event": "compress",
                            "task": task,
                            "setting": setting,
                            "done": index + 1,
                            "n": len(windows),
                            "unique": len(unique),
                            "elapsed_s": round(time.time() - started, 1),
                        }
                    ),
                    flush=True,
                )
            memories.append(unique[key])
        tmp = mem_path.with_suffix(".pt.tmp")
        torch.save({"memories": memories, "ids": [item["id"] for item in windows]}, tmp)
        tmp.replace(mem_path)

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
            h, r, y = window["h"], window["r"], window["y"]
            nll: dict[str, float | None] = {}
            if int(h.numel()) + int(r.numel()) + int(y.numel()) <= MAX_POSITION:
                nll["FullContext"] = auditor.nll(torch.cat([h, r]), y, None)
            else:
                nll["FullContext"] = None
            nll["RecentOnly"] = auditor.nll(r, y, None)
            nll["GoldMemory"] = auditor.nll(r, y, memories[index])
            nll["MismatchMemory"] = auditor.nll(r, y, memories[partner])
            nll["MeanMemory"] = auditor.nll(r, y, mean_soft)
            record: dict[str, Any] = {
                "task": task,
                "setting": setting,
                "sample_id": window["id"],
                "group_id": window["group_id"],
                "partner_sample_id": windows[partner]["id"],
                "partner_group_id": windows[partner]["group_id"],
                "partner_shift": (partner - index) % len(windows),
                "lengths": {
                    "h": int(h.numel()),
                    "r": int(r.numel()),
                    "y": int(y.numel()),
                    "soft": int(memories[index].size(1)),
                    "segments": window["segments"],
                },
                "nll": nll,
            }
            if generate and tokenizer is not None:
                prompt = window["prompt"]
                gold_text = window["answer"]
                predictions = {}
                arms = {
                    "FullContext": (torch.cat([h, prompt]) if int(h.numel()) + int(prompt.numel()) < MAX_POSITION else None, None),
                    "RecentOnly": (prompt, None),
                    "GoldMemory": (prompt, memories[index]),
                    "MismatchMemory": (prompt, memories[partner]),
                    "MeanMemory": (prompt, mean_soft),
                }
                for name, (prefix, soft) in arms.items():
                    if prefix is None:
                        predictions[name] = None
                        continue
                    tokens = auditor.greedy(prefix, soft, max_new)
                    text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
                    predictions[name] = {
                        "text": text,
                        "n_tokens": len(tokens),
                        "answer_contains": bool(answer_contains(text, gold_text)),
                        "token_f1": token_f1(text, gold_text),
                    }
                record["generation"] = predictions  # reference answers are not written out
            line = json.dumps(record, ensure_ascii=False, sort_keys=True)
            handle.write(line + "\n")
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
    ordered = [done[window["id"]] for window in windows]
    return ordered, geometry


def build_continuation(docs: list[dict[str, Any]], history: int, recent_max: int, target: int, n_segments: int, limit: int) -> list[dict[str, Any]]:
    need = history + recent_max + target
    pairs = round_robin_spans([(doc["sample_id"], doc["ids"]) for doc in docs], need, need, limit)
    windows = []
    for ordinal, (doc_id, span) in enumerate(pairs):
        for recent in (64, 256, 512):
            if recent > recent_max:
                continue
            h_ids, r_ids, y_ids = slice_aligned_window(span, history, recent, target, recent_max)
            windows.append(
                {
                    "id": f"{doc_id}#w{ordinal:04d}#r{recent}",
                    "group_id": doc_id,
                    "memory_key": f"{doc_id}#w{ordinal:04d}#s{n_segments}",
                    "h": h_ids.contiguous(),
                    "r": r_ids.contiguous(),
                    "y": y_ids.contiguous(),
                    "n_segments": n_segments,
                    "segments": even_segments(history, n_segments),
                    "recent": recent,
                }
            )
    return windows


def build_qa_windows(dialogues: list[dict[str, Any]], questions: list[dict[str, Any]], tokenizer, token_budget: int | None) -> list[dict[str, Any]]:
    by_id = {row["sample_id"]: row["ids"] for row in dialogues}
    lengths = {key: int(value.numel()) for key, value in by_id.items()}
    if token_budget is None:
        budget = min(lengths.values())
    else:
        budget = token_budget
    if any(length < budget for length in lengths.values()):
        raise RuntimeError("dialogue shorter than the shared history budget")
    segments_n = (budget + MAX_SEGMENT - 1) // MAX_SEGMENT
    segments = even_segments(budget, segments_n)
    windows = []
    for question in questions:
        history = by_id[question["group_id"]][-budget:]
        prompt_text = f"Question: {question['question']}\nAnswer:"
        prompt = tokenizer(
            prompt_text, add_special_tokens=False, truncation=False, return_tensors="pt"
        ).input_ids[0]
        answer = tokenizer(
            " " + question["answer"], add_special_tokens=False, truncation=False, return_tensors="pt"
        ).input_ids[0]
        if int(prompt.numel()) < 1 or int(answer.numel()) < 1:
            continue
        if int(answer.numel()) > 64:
            answer = answer[:64]
        windows.append(
            {
                "id": question["sample_id"],
                "group_id": question["group_id"],
                "memory_key": question["group_id"],
                "h": history.contiguous(),
                "r": prompt.contiguous(),
                "y": answer.contiguous(),
                "prompt": prompt.contiguous(),
                "answer": question["answer"],
                "n_segments": segments_n,
                "segments": segments,
                "category": question["category"],
            }
        )
    return windows


def length_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    def mean(name: str) -> float:
        return sum(row["lengths"][name] for row in rows) / len(rows)

    return {"h": mean("h"), "r": mean("r"), "y": mean("y"), "soft": mean("soft")}


def dump_per_sample(out_dir: Path) -> None:
    path = out_dir / "per_sample.jsonl"
    sources = sorted(out_dir.glob("rows_*.jsonl"))
    with path.open("w", encoding="utf-8") as handle:
        for row_path in sources:
            with row_path.open(encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        handle.write(line if line.endswith("\n") else line + "\n")


def hash_weights(model_dir: Path, out_dir: Path) -> dict[str, str]:
    names = [
        "config.json",
        "pytorch_model.bin.index.json",
        "pytorch_model-00001-of-00002.bin",
        "pytorch_model-00002-of-00002.bin",
    ]
    hashes = {name: sha256_file(model_dir / name) for name in names}
    write_json(out_dir / "sha256.json", {"model_dir": str(model_dir), "sha256": hashes})
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(f"{MOC_ROOT}/omni-agent-memory/outputs/public_compressor_audit/autocompressor_llama2_7b"),
    )
    parser.add_argument("--natural-n", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--cpu-tests-only", action="store_true")
    parser.add_argument("--tasks", default="swe,natural,qa")
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run_cpu_tests()
    if args.cpu_tests_only:
        return

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = {item.strip() for item in args.tasks.split(",") if item.strip()}
    hash_thread = Thread(target=hash_weights, args=(MODEL_DIR, out_dir))
    hash_thread.start()
    import transformers

    config = {
        "model_dir": str(MODEL_DIR),
        "source_dir": str(SOURCE_DIR),
        "swe_cache": str(SWE_CACHE),
        "split_policy": "swe val only; locomo validation conv-47/conv-48; compact-bench first 40 sha256(sample_id) dev sessions; confirm and test unread for scoring",
        "summary_length": SUMMARY_LENGTH,
        "max_position_embeddings": MAX_POSITION,
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "natural_n": args.natural_n,
        "tasks": sorted(tasks),
        "python": sys.executable,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "position_note": "Llama AutoCompressor applies RoPE to soft-prefix tokens. The audit uses that released behavior and does not pass custom position_ids.",
        "compact_text_note": "Continuation text keeps user, assistant, and system messages and drops role=tool so tool-result dumps are not the document.",
    }
    write_json(out_dir / "run_config.json", config)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the audit")

    from transformers import AutoTokenizer

    model, llama, device = load_model(MODEL_DIR, SOURCE_DIR)
    auditor = Auditor(model, device)
    gpu_report = run_gpu_tests(auditor)
    write_json(out_dir / "unit_test.json", gpu_report)

    swe_summary: dict[str, Any] = {}
    natural_summary: dict[str, Any] = {}
    if "swe" in tasks:
        minicpm = AutoTokenizer.from_pretrained(MINICPM_DIR, trust_remote_code=True)
        swe_rows = load_swe_val(SWE_CACHE, minicpm, llama, out_dir / "swe_val_llama_tokens.pt")
        for name, history, recent, segments in (
            ("1a_r512", 2048, 512, 1),
            ("1a_r128", 2048, 128, 1),
            ("1b_r512", 4096, 512, 2),
            ("1b_r128", 4096, 128, 2),
        ):
            windows = make_swe_windows(swe_rows, history, recent, 256, segments)
            print(json.dumps({"event": "swe_windows", "setting": name, "n": len(windows)}), flush=True)
            if len(windows) < 32:
                raise RuntimeError(f"{name} kept only {len(windows)} samples")
            rows, geometry = score_windows(
                auditor, windows, task="swe", setting=name, out_dir=out_dir, generate=False, tokenizer=None, max_new=0
            )
            swe_summary[name] = {
                "decomposition": decompose(rows),
                "geometry": geometry,
                "lengths": length_summary(rows),
                "n_source": len(swe_rows),
                "n_kept": len(windows),
            }
        write_json(out_dir / "swe_audit_summary.json", swe_summary)

    if "natural" in tasks or "qa" in tasks:
        if "natural" in tasks:
            docs = load_compact_dev_text(COMPACT_PATH, llama, 40)
            kept = sum(doc["kept_chars"] for doc in docs)
            total = sum(doc["total_chars"] for doc in docs)
            natural_summary["compact_bench_dev"] = {
                "n_docs": len(docs),
                "kept_char_fraction": kept / total if total else None,
                "token_counts": [int(doc["ids"].numel()) for doc in docs],
            }
            for name, history, segments in (("s1", 2048, 1), ("s2", 4096, 2)):
                windows = build_continuation(docs, history, 512, 256, segments, args.natural_n)
                by_recent: dict[int, list[dict[str, Any]]] = {}
                for window in windows:
                    by_recent.setdefault(int(window["recent"]), []).append(window)
                natural_summary["compact_bench_dev"][name] = {}
                for recent, group in sorted(by_recent.items()):
                    if len(group) < 40:
                        raise RuntimeError(
                            f"compact {name} r{recent} produced {len(group)} windows, "
                            "need at least 40 disjoint windows."
                        )
                    if len(group) < args.natural_n:
                        print(
                            json.dumps(
                                {
                                    "event": "compact_window_cap",
                                    "setting": f"{name}_r{recent}",
                                    "n": len(group),
                                    "requested": args.natural_n,
                                    "note": "using every disjoint window the dev documents can supply",
                                }
                            ),
                            flush=True,
                        )
                    rows, geometry = score_windows(
                        auditor,
                        group,
                        task="compact",
                        setting=f"{name}_r{recent}",
                        out_dir=out_dir,
                        generate=False,
                        tokenizer=None,
                        max_new=0,
                    )
                    natural_summary["compact_bench_dev"][name][f"r{recent}"] = {
                        "decomposition": decompose(rows),
                        "geometry": geometry,
                        "lengths": length_summary(rows),
                        "n": len(rows),
                    }
            dialogues, _questions = load_locomo_validation(LOCOMO_PATH, LOCOMO_VAL_IDS, llama)
            natural_summary["locomo_validation_continuation"] = {
                "n_dialogues": len(dialogues),
                "dialogue_tokens": {row["sample_id"]: int(row["ids"].numel()) for row in dialogues},
            }
            locomo_docs = [{"sample_id": row["sample_id"], "ids": row["ids"]} for row in dialogues]
            for name, history, segments in (("s1", 2048, 1), ("s2", 4096, 2)):
                locomo_windows = build_continuation(locomo_docs, history, 512, 256, segments, limit=10_000)
                by_recent: dict[int, list[dict[str, Any]]] = {}
                for window in locomo_windows:
                    by_recent.setdefault(int(window["recent"]), []).append(window)
                natural_summary["locomo_validation_continuation"][name] = {}
                for recent, group in sorted(by_recent.items()):
                    n_docs = len({window["group_id"] for window in group})
                    if len(group) < 2 or n_docs < 2:
                        natural_summary["locomo_validation_continuation"][name][f"r{recent}"] = {
                            "n": len(group),
                            "n_docs": n_docs,
                            "skipped": "need two documents",
                        }
                        continue
                    rows, geometry = score_windows(
                        auditor,
                        group,
                        task="locomo_lm",
                        setting=f"{name}_r{recent}",
                        out_dir=out_dir,
                        generate=False,
                        tokenizer=None,
                        max_new=0,
                    )
                    natural_summary["locomo_validation_continuation"][name][f"r{recent}"] = {
                        "decomposition": decompose(rows),
                        "geometry": geometry,
                        "lengths": length_summary(rows),
                        "n": len(rows),
                    }
        if "qa" in tasks:
            dialogues, questions = load_locomo_validation(LOCOMO_PATH, LOCOMO_VAL_IDS, llama)
            qa_windows = build_qa_windows(dialogues, questions, llama, token_budget=None)
            rows, geometry = score_windows(
                auditor,
                qa_windows,
                task="locomo_qa",
                setting="full_history",
                out_dir=out_dir,
                generate=True,
                tokenizer=llama,
                max_new=args.max_new_tokens,
            )
            generation = {}
            for arm in ("RecentOnly", "GoldMemory", "MismatchMemory", "MeanMemory", "FullContext"):
                preds = [row["generation"].get(arm) for row in rows if row.get("generation")]
                preds = [item for item in preds if item]
                if not preds:
                    generation[arm] = None
                    continue
                generation[arm] = {
                    "n": len(preds),
                    "answer_contains": sum(bool(item["answer_contains"]) for item in preds) / len(preds),
                    "token_f1": sum(float(item["token_f1"]) for item in preds) / len(preds),
                }
            gold_f1 = []
            mismatch_f1 = []
            for row in rows:
                gen = row.get("generation") or {}
                if gen.get("GoldMemory") and gen.get("MismatchMemory"):
                    gold_f1.append(float(gen["GoldMemory"]["token_f1"]))
                    mismatch_f1.append(float(gen["MismatchMemory"]["token_f1"]))
            natural_summary["locomo_validation_qa"] = {
                "n": len(rows),
                "n_dialogues": len(dialogues),
                "dialogue_tokens": {row["sample_id"]: int(row["ids"].numel()) for row in dialogues},
                "history_tokens": int(qa_windows[0]["h"].numel()) if qa_windows else None,
                "n_segments": int(qa_windows[0]["n_segments"]) if qa_windows else None,
                "decomposition": decompose(rows),
                "geometry_note": "Questions share a conversation-level summary. Sample-weighted cosine is dominated by exact duplicates; geometry below is over the N question copies.",
                "geometry": geometry,
                "lengths": length_summary(rows),
                "generation": generation,
                "token_f1_gold_minus_mismatch": paired_bootstrap_ci(
                    [g - m for g, m in zip(gold_f1, mismatch_f1)]
                ),
            }
        write_json(out_dir / "natural_text_audit_summary.json", natural_summary)

    hash_thread.join()
    dump_per_sample(out_dir)
    print(json.dumps({"event": "done", "output_dir": str(out_dir)}), flush=True)


if __name__ == "__main__":
    main()
