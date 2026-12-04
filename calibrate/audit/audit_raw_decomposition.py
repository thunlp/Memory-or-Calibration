#!/usr/bin/env python3
"""Raw-text decomposition and same-repository donors.

Reads the published and 2026-11-16 spectrum rows. Does not write into those
directories. Windows are rebuilt with the original builders and kept only
when sample ids, donor ids, and target lengths match the saved rows.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_domain_spectrum import (  # noqa: E402
    DOC_DIR,
    HISTORY,
    LIMIT,
    NEED,
    RECENT,
    TARGET,
    llama_tokenizer,
    load_saved_docs,
    mistral_tokenizer,
    windows_from_docs,
)
from audit_public_autocompressor import (  # noqa: E402
    COMPACT_PATH,
    MODEL_DIR,
    SOURCE_DIR,
    SWE_CACHE,
    Auditor,
    _ci_bounds,
    bootstrap_ratio,
    build_continuation,
    choose_partner,
    load_compact_dev_text,
    load_model,
    load_swe_val,
    make_swe_windows,
)
from audit_public_icae import BASE_DIR, continuation_windows, load_runtime  # noqa: E402
from audit_metrics import paired_bootstrap_ci  # noqa: E402

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
OUT = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/raw_decomposition")
PUB = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/public_compressor_audit")
SPEC = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/domain_spectrum")
LLAMA_SWE = PUB / "autocompressor_llama2_7b" / "swe_val_llama_tokens.pt"
MISTRAL_SWE = PUB / "icae_mistral_7b" / "swe_val_mistral_tokens.pt"
ICAE_CKPT = Path(f"{MOC_ROOT}/compressors/icae/mistral_7b_pretrained_icae.safetensors")
N_BOOT = 10000
SEED = 42
RECENT_TOLERANCE = 1e-4
DOMAINS = ("swe", "prose", "repo", "calls", "gsm")
ROW_PATHS = {
    ("autocompressor", "swe"): PUB / "autocompressor_llama2_7b" / "rows_swe_1a_r512.jsonl",
    ("autocompressor", "prose"): PUB / "autocompressor_llama2_7b" / "rows_compact_s1_r512.jsonl",
    ("autocompressor", "repo"): SPEC / "autocompressor" / "rows_repo_h2048_r512.jsonl",
    ("autocompressor", "calls"): SPEC / "autocompressor" / "rows_calls_h2048_r512.jsonl",
    ("autocompressor", "gsm"): SPEC / "autocompressor" / "rows_gsm_h2048_r512.jsonl",
    ("icae", "swe"): PUB / "icae_mistral_7b" / "rows_swe_1a_r512.jsonl",
    ("icae", "prose"): PUB / "icae_mistral_7b" / "rows_compact_s1_r512.jsonl",
    ("icae", "repo"): SPEC / "icae" / "rows_repo_h2048_r512.jsonl",
    ("icae", "calls"): SPEC / "icae" / "rows_calls_h2048_r512.jsonl",
    ("icae", "gsm"): SPEC / "icae" / "rows_gsm_h2048_r512.jsonl",
}
MEMORY_PATHS = {
    "autocompressor": SPEC / "autocompressor" / "memories_repo_h2048_r512.pt",
    "icae": SPEC / "icae" / "memories_repo_h2048_r512.pt",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def release(*objects: Any) -> None:
    for item in objects:
        del item
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def rebuild(model: str, domain: str, tokenizer) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    saved = read_jsonl(ROW_PATHS[(model, domain)])
    if domain == "swe":
        cache = LLAMA_SWE if model == "autocompressor" else MISTRAL_SWE
        source = load_swe_val(SWE_CACHE, None, tokenizer, cache)
        windows = make_swe_windows(source, HISTORY, RECENT, TARGET, 1)
    elif domain == "prose":
        docs = load_compact_dev_text(COMPACT_PATH, tokenizer, 40)
        if model == "autocompressor":
            built = build_continuation(docs, HISTORY, RECENT, TARGET, 1, 200)
            windows = [item for item in built if int(item["recent"]) == RECENT]
        else:
            windows = continuation_windows(docs, HISTORY, RECENT, TARGET, 200)
    else:
        windows = windows_from_docs(load_saved_docs(domain), tokenizer)
    by_id = {item["id"]: item for item in windows}
    if len(by_id) != len(windows):
        raise RuntimeError(f"{model}/{domain} rebuilt duplicate ids")
    ordered = []
    for row in saved:
        window = by_id.get(row["sample_id"])
        if window is None:
            raise RuntimeError(f"{model}/{domain} missing window {row['sample_id']}")
        ordered.append(window)
    groups = [str(item["group_id"]) for item in ordered]
    for index, row in enumerate(saved):
        partner = choose_partner(index, groups)
        if partner is None or ordered[partner]["id"] != row["partner_sample_id"]:
            raise RuntimeError(f"{model}/{domain} donor mismatch at {row['sample_id']}")
        if int(ordered[index]["h"].numel()) != int(row["lengths"]["h"]):
            raise RuntimeError(f"{model}/{domain} history length mismatch")
        if int(ordered[index]["r"].numel()) != int(row["lengths"]["r"]):
            raise RuntimeError(f"{model}/{domain} recent length mismatch")
        if int(ordered[index]["y"].numel()) != int(row["lengths"]["y"]):
            raise RuntimeError(f"{model}/{domain} target length mismatch")
    return ordered, saved


def char_spans(tokenizer, text: str, token_ids: list[int]) -> list[tuple[int, int]]:
    if getattr(tokenizer, "is_fast", False):
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if list(encoded["input_ids"]) != token_ids:
            raise RuntimeError("offset tokenizer ids disagree with the scoring ids")
        offsets = [(int(start), int(end)) for start, end in encoded["offset_mapping"]]
    else:
        pieces = tokenizer.sp_model.encode_as_immutable_proto(text).pieces
        offsets = [(int(piece.begin), int(piece.end)) for piece in pieces]
        if [int(piece.id) for piece in pieces] != token_ids:
            raise RuntimeError("sentencepiece ids disagree with the scoring ids")
    if len(offsets) != len(token_ids):
        raise RuntimeError("offset count mismatch")
    if any(start < 0 or end < start or end > len(text) for start, end in offsets):
        raise RuntimeError("an offset falls outside the source text")
    return offsets


def repo_spans(tokenizer) -> dict[str, dict[str, Any]]:
    """Character spans of each audited repo window, keyed by sample id."""
    docs = load_saved_docs("repo")
    buckets = []
    for row in docs:
        ids = tokenizer(row["text"], add_special_tokens=False, truncation=False, return_tensors="pt").input_ids[0]
        offsets = char_spans(tokenizer, row["text"], ids.tolist())
        starts = []
        cursor = 0
        count = int(ids.numel())
        while cursor + NEED <= count:
            starts.append(cursor)
            cursor += NEED
        buckets.append((row["doc_id"], starts, offsets))
    cursors = [0] * len(buckets)
    spans: dict[str, dict[str, tuple[int, int]]] = {}
    chosen = 0
    while chosen < LIMIT:
        progressed = False
        for index, (doc_id, starts, offsets) in enumerate(buckets):
            if cursors[index] >= len(starts):
                continue
            token_start = starts[cursors[index]]
            cursors[index] += 1
            full = _cover(offsets, token_start, token_start + NEED)
            history = _cover(offsets, token_start, token_start + HISTORY)
            spans[f"{doc_id}#w{chosen:04d}"] = {"full": full, "history": history, "repo": doc_id}
            chosen += 1
            progressed = True
            if chosen >= LIMIT:
                break
        if not progressed:
            break
    return spans


def _cover(offsets: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    piece = offsets[start:end]
    return (min(item[0] for item in piece), max(item[1] for item in piece))


def overlaps(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def same_repo_donors(windows: list[dict[str, Any]], spans: dict[str, dict[str, Any]]) -> tuple[list[int | None], int]:
    groups = [str(item["group_id"]) for item in windows]
    donors: list[int | None] = []
    missing = 0
    width = len(windows)
    for index, window in enumerate(windows):
        found = None
        own = spans[window["id"]]["full"]
        for shift in range(1, width):
            partner = (index + shift) % width
            if groups[partner] != groups[index]:
                continue
            donor_history = spans[windows[partner]["id"]]["history"]
            if overlaps(donor_history, own):
                continue
            found = partner
            break
        if found is None:
            missing += 1
        donors.append(found)
    return donors, missing


def check() -> None:
    report = {}
    for model, tokenizer in (
        ("autocompressor", llama_tokenizer()),
        ("icae", mistral_tokenizer()),
    ):
        report[model] = {}
        spans = repo_spans(tokenizer)
        for domain in DOMAINS:
            windows, saved = rebuild(model, domain, tokenizer)
            item = {"n": len(saved), "groups": len({row["group_id"] for row in saved})}
            if domain == "repo":
                if set(spans) != {row["sample_id"] for row in saved}:
                    raise RuntimeError(f"{model} repo span ids do not match the audited windows")
                donors, missing = same_repo_donors(windows, spans)
                item["same_repo_missing"] = missing
                item["same_repo_kept"] = len(saved) - missing
            report[model][domain] = item
            print(json.dumps({"model": model, "domain": domain, **item}), flush=True)
    write_json(OUT / "alignment.json", report)


def load_done(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    return {row["sample_id"]: row for row in read_jsonl(path)}


def assert_recent(records: list[dict[str, Any]], model: str, domain: str) -> float:
    gap = max(abs(float(row["raw_recent"]) - float(row["audit_recent"])) for row in records)
    print(json.dumps({"event": "recent_gap", "model": model, "domain": domain, "max_abs": gap}), flush=True)
    if gap > RECENT_TOLERANCE:
        write_json(OUT / "STOP.json", {"model": model, "domain": domain, "max_abs": gap})
        raise RuntimeError(f"RawRecent gap {gap} on {model}/{domain}")
    return gap


def score_model(kind: str) -> None:
    if kind == "autocompressor":
        model, tokenizer, device = load_model(MODEL_DIR, SOURCE_DIR)
        auditor = Auditor(model, device)

        def raw_nll(context: torch.Tensor, target: torch.Tensor) -> float:
            return auditor.nll(context, target, None)

        def memory_nll(context: torch.Tensor, target: torch.Tensor, memory: torch.Tensor) -> float:
            return auditor.nll(context, target, memory)

    else:
        runtime, tokenizer = load_runtime(ICAE_CKPT)
        model = runtime.model
        auditor = runtime

        def raw_nll(context: torch.Tensor, target: torch.Tensor) -> float:
            return runtime.nll(context, target, None)

        def memory_nll(context: torch.Tensor, target: torch.Tensor, memory: torch.Tensor) -> float:
            return runtime.nll(context, target, memory)

    spans = repo_spans(tokenizer)
    for domain in DOMAINS:
        windows, saved = rebuild(kind, domain, tokenizer)
        path = OUT / kind / f"{domain}.jsonl"
        done = load_done(path)
        for index, (window, row) in enumerate(zip(windows, saved)):
            if row["sample_id"] in done:
                continue
            donor = next(item for item in windows if item["id"] == row["partner_sample_id"])
            recent = raw_nll(window["r"], window["y"])
            gold = raw_nll(torch.cat([window["h"], window["r"]]), window["y"])
            mismatch = raw_nll(torch.cat([donor["h"], window["r"]]), window["y"])
            record = {
                "sample_id": row["sample_id"],
                "donor_id": row["partner_sample_id"],
                "y_tokens": int(window["y"].numel()),
                "raw_recent": recent,
                "raw_gold": gold,
                "raw_mismatch": mismatch,
                "audit_recent": row["nll"]["RecentOnly"],
                "audit_gold": row["nll"]["GoldMemory"],
                "audit_mismatch": row["nll"]["MismatchMemory"],
                "audit_full": row["nll"].get("FullContext"),
            }
            append_jsonl(path, record)
            done[row["sample_id"]] = record
            if index % 20 == 0:
                print(json.dumps({"event": "raw", "model": kind, "domain": domain, "done": index + 1, "n": len(saved)}), flush=True)
        ordered = [done[row["sample_id"]] for row in saved]
        assert_recent(ordered, kind, domain)
        if domain != "repo":
            continue
        donors, missing = same_repo_donors(windows, spans)
        blob = torch.load(MEMORY_PATHS[kind], map_location="cpu", weights_only=False)
        memories = {sample_id: tensor for sample_id, tensor in zip(blob["ids"], blob["memories"])}
        same_path = OUT / kind / "repo_samerepo.jsonl"
        same_done = load_done(same_path)
        for index, (window, row) in enumerate(zip(windows, saved)):
            donor_index = donors[index]
            if donor_index is None or row["sample_id"] in same_done:
                continue
            donor = windows[donor_index]
            memory = memories[donor["id"]]
            record = {
                "sample_id": row["sample_id"],
                "donor_id": donor["id"],
                "cross_donor_id": row["partner_sample_id"],
                "y_tokens": int(window["y"].numel()),
                "compressor_mismatch": memory_nll(window["r"], window["y"], memory),
                "raw_mismatch": raw_nll(torch.cat([donor["h"], window["r"]]), window["y"]),
                "audit_recent": row["nll"]["RecentOnly"],
                "audit_gold": row["nll"]["GoldMemory"],
                "audit_mismatch": row["nll"]["MismatchMemory"],
                "raw_recent": done[row["sample_id"]]["raw_recent"],
                "raw_gold": done[row["sample_id"]]["raw_gold"],
            }
            append_jsonl(same_path, record)
            same_done[row["sample_id"]] = record
        write_json(
            OUT / kind / "repo_samerepo_counts.json",
            {"missing": missing, "kept": len(saved) - missing, "scored": len(same_done)},
        )
    release(model, auditor)


def positive(ci: dict[str, Any]) -> bool:
    return ci.get("mean") is not None and float(ci["ci_low"]) > 0.0


def joint_diffs(calib_a: list[float], content_a: list[float], total_a: list[float], calib_b: list[float], content_b: list[float], total_b: list[float]) -> dict[str, Any]:
    width = len(calib_a)
    if not all(len(column) == width for column in (content_a, total_a, calib_b, content_b, total_b)):
        raise RuntimeError("paired columns differ in length")
    rng = random.Random(SEED)
    share_draws = []
    calib_draws = []
    content_draws = []
    for _ in range(N_BOOT):
        calib_a_sum = content_a_sum = total_a_sum = 0.0
        calib_b_sum = content_b_sum = total_b_sum = 0.0
        for _index in range(width):
            pick = rng.randrange(width)
            calib_a_sum += calib_a[pick]
            content_a_sum += content_a[pick]
            total_a_sum += total_a[pick]
            calib_b_sum += calib_b[pick]
            content_b_sum += content_b[pick]
            total_b_sum += total_b[pick]
        calib_draws.append((calib_a_sum - calib_b_sum) / width)
        content_draws.append((content_a_sum - content_b_sum) / width)
        if total_a_sum != 0.0 and total_b_sum != 0.0:
            share_draws.append(calib_a_sum / total_a_sum - calib_b_sum / total_b_sum)
    calib_low, calib_high = _ci_bounds(calib_draws)
    content_low, content_high = _ci_bounds(content_draws)
    share_low, share_high = _ci_bounds(share_draws) if share_draws else (None, None)
    return {
        "delta_calib": {
            "mean": sum(calib_a) / width - sum(calib_b) / width,
            "ci_low": calib_low,
            "ci_high": calib_high,
        },
        "delta_content": {
            "mean": sum(content_a) / width - sum(content_b) / width,
            "ci_low": content_low,
            "ci_high": content_high,
        },
        "share": {
            "mean": (sum(calib_a) / sum(total_a)) - (sum(calib_b) / sum(total_b)),
            "ci_low": share_low,
            "ci_high": share_high,
            "n_defined": len(share_draws),
        },
    }


def arm_summary(recent: list[float], gold: list[float], mismatch: list[float]) -> dict[str, Any]:
    total = [left - right for left, right in zip(recent, gold)]
    calib = [left - right for left, right in zip(recent, mismatch)]
    content = [left - right for left, right in zip(mismatch, gold)]
    return {
        "n": len(recent),
        "delta_total": paired_bootstrap_ci(total),
        "delta_calib": paired_bootstrap_ci(calib),
        "delta_content": paired_bootstrap_ci(content),
        "share_calib": bootstrap_ratio(calib, total),
        "columns": {"total": total, "calib": calib, "content": content},
    }


def fmt(ci: dict[str, Any], digits: int = 3) -> str:
    return f"{ci['mean']:.{digits}f} [{ci['ci_low']:.{digits}f}, {ci['ci_high']:.{digits}f}]"


def fmt_share(summary: dict[str, Any]) -> str:
    if not positive(summary["delta_total"]):
        return "share not reported"
    return fmt(summary["share_calib"])


def unrounded(ci: dict[str, Any]) -> str:
    return f"{ci['mean']:.12f} [{ci['ci_low']:.12f}, {ci['ci_high']:.12f}]"


def report() -> None:
    payload: dict[str, Any] = {"raw": {}, "same_repo": {}, "recent_gap": {}, "full_gap": {}}
    lines = ["# Raw-text decomposition and same-repository donors", "", "Statistics: 10,000 paired bootstrap resamples, seed 42, quantile indices `int(0.025*(n-1))` and `int(0.975*(n-1))`.", ""]
    lines += ["## Part 1: raw-text decomposition", ""]
    lines += ["| Decoder | Domain | N | raw Δ_total | raw Δ_calib | raw Δ_content | raw calib share |", "|---|---|---:|---:|---:|---:|---:|"]
    unrounded_lines = ["", "Unrounded means:", "", "| Decoder | Domain | raw Δ_total | raw Δ_calib | raw Δ_content | raw calib share |", "|---|---|---|---|---|---|"]
    compare_lines = ["", "## Part 1: compressor minus raw", "", "| Decoder | Domain | N | Δ_calib diff | Δ_content diff | calib share diff |", "|---|---|---:|---:|---:|---:|"]
    compare_raw = ["", "Unrounded:", "", "| Decoder | Domain | Δ_calib diff | Δ_content diff | calib share diff |", "|---|---|---|---|---|"]
    for kind in ("autocompressor", "icae"):
        payload["raw"][kind] = {}
        for domain in DOMAINS:
            rows = read_jsonl(OUT / kind / f"{domain}.jsonl")
            saved = read_jsonl(ROW_PATHS[(kind, domain)])
            if [row["sample_id"] for row in rows] != [row["sample_id"] for row in saved]:
                raise RuntimeError(f"{kind}/{domain} jsonl order differs from the audit")
            recent_gap = max(abs(float(row["raw_recent"]) - float(row["audit_recent"])) for row in rows)
            full_values = [row for row in rows if row.get("audit_full") is not None]
            full_gap = max(abs(float(row["raw_gold"]) - float(row["audit_full"])) for row in full_values)
            payload["recent_gap"][f"{kind}/{domain}"] = recent_gap
            payload["full_gap"][f"{kind}/{domain}"] = {"max_abs": full_gap, "n": len(full_values), "missing": len(rows) - len(full_values)}
            if recent_gap > RECENT_TOLERANCE:
                raise RuntimeError(f"refusing to report {kind}/{domain}; RawRecent gap {recent_gap}")
            raw = arm_summary(
                [float(row["raw_recent"]) for row in rows],
                [float(row["raw_gold"]) for row in rows],
                [float(row["raw_mismatch"]) for row in rows],
            )
            comp = arm_summary(
                [float(row["audit_recent"]) for row in rows],
                [float(row["audit_gold"]) for row in rows],
                [float(row["audit_mismatch"]) for row in rows],
            )
            diffs = joint_diffs(
                comp["columns"]["calib"], comp["columns"]["content"], comp["columns"]["total"],
                raw["columns"]["calib"], raw["columns"]["content"], raw["columns"]["total"],
            )
            report_share_diff = positive(comp["delta_total"]) and positive(raw["delta_total"])
            payload["raw"][kind][domain] = {
                "raw": {key: raw[key] for key in ("n", "delta_total", "delta_calib", "delta_content", "share_calib")},
                "compressor": {key: comp[key] for key in ("n", "delta_total", "delta_calib", "delta_content", "share_calib")},
                "difference": diffs,
                "report_share_difference": report_share_diff,
            }
            lines.append(
                f"| {kind} | {domain} | {raw['n']} | {fmt(raw['delta_total'])} | {fmt(raw['delta_calib'])} | {fmt(raw['delta_content'])} | {fmt_share(raw)} |"
            )
            raw_share = "share not reported" if not positive(raw["delta_total"]) else unrounded(raw["share_calib"])
            unrounded_lines.append(
                f"| {kind} | {domain} | {unrounded(raw['delta_total'])} | {unrounded(raw['delta_calib'])} | {unrounded(raw['delta_content'])} | {raw_share} |"
            )
            share_cell = "share diff not reported" if not report_share_diff else fmt(diffs["share"])
            compare_lines.append(
                f"| {kind} | {domain} | {raw['n']} | {fmt(diffs['delta_calib'])} | {fmt(diffs['delta_content'])} | {share_cell} |"
            )
            share_raw = "share diff not reported" if not report_share_diff else unrounded(diffs["share"])
            compare_raw.append(
                f"| {kind} | {domain} | {unrounded(diffs['delta_calib'])} | {unrounded(diffs['delta_content'])} | {share_raw} |"
            )
    lines += unrounded_lines
    lines += compare_lines
    lines += compare_raw

    lines += ["", "## Part 2: same-repository donors on repository code", ""]
    lines += ["| Decoder | Version | N | Dropped | Δ_total | Δ_calib | Δ_content | calib share |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    same_unrounded = ["", "Unrounded:", "", "| Decoder | Version | Δ_total | Δ_calib | Δ_content | calib share |", "|---|---|---|---|---|"]
    pair_lines = ["", "| Decoder | Version | Intersection N | Δ_calib(same repo) − Δ_calib(cross repo) |", "|---|---|---:|---:|"]
    pair_raw = ["", "Unrounded:", "", "| Decoder | Version | Δ_calib diff |", "|---|---|---|"]
    for kind in ("autocompressor", "icae"):
        counts = json.loads((OUT / kind / "repo_samerepo_counts.json").read_text(encoding="utf-8"))
        rows = read_jsonl(OUT / kind / "repo_samerepo.jsonl")
        if len(rows) != counts["kept"]:
            raise RuntimeError(f"{kind} same-repo scored {len(rows)} != kept {counts['kept']}")
        versions = {
            "compressor": arm_summary(
                [float(row["audit_recent"]) for row in rows],
                [float(row["audit_gold"]) for row in rows],
                [float(row["compressor_mismatch"]) for row in rows],
            ),
            "raw": arm_summary(
                [float(row["raw_recent"]) for row in rows],
                [float(row["raw_gold"]) for row in rows],
                [float(row["raw_mismatch"]) for row in rows],
            ),
        }
        cross = {
            "compressor": [float(row["audit_recent"]) - float(row["audit_mismatch"]) for row in rows],
        }
        payload["same_repo"][kind] = {"counts": counts}
        for name, summary in versions.items():
            lines.append(
                f"| {kind} | {name} | {summary['n']} | {counts['missing']} | {fmt(summary['delta_total'])} | {fmt(summary['delta_calib'])} | {fmt(summary['delta_content'])} | {fmt_share(summary)} |"
            )
            share_raw = "share not reported" if not positive(summary["delta_total"]) else unrounded(summary["share_calib"])
            same_unrounded.append(
                f"| {kind} | {name} | {unrounded(summary['delta_total'])} | {unrounded(summary['delta_calib'])} | {unrounded(summary['delta_content'])} | {share_raw} |"
            )
            payload["same_repo"][kind][name] = {key: summary[key] for key in ("n", "delta_total", "delta_calib", "delta_content", "share_calib")}
        comp_diff = [same - cross for same, cross in zip(versions["compressor"]["columns"]["calib"], cross["compressor"])]
        comp_ci = paired_bootstrap_ci(comp_diff)
        pair_lines.append(f"| {kind} | compressor | {len(rows)} | {fmt(comp_ci)} |")
        pair_raw.append(f"| {kind} | compressor | {unrounded(comp_ci)} |")
        raw_rows = read_jsonl(OUT / kind / "repo.jsonl")
        by_id = {row["sample_id"]: row for row in raw_rows}
        raw_cross = [float(by_id[row["sample_id"]]["raw_recent"]) - float(by_id[row["sample_id"]]["raw_mismatch"]) for row in rows]
        raw_diff = [same - cross_value for same, cross_value in zip(versions["raw"]["columns"]["calib"], raw_cross)]
        raw_ci = paired_bootstrap_ci(raw_diff)
        pair_lines.append(f"| {kind} | raw | {len(rows)} | {fmt(raw_ci)} |")
        pair_raw.append(f"| {kind} | raw | {unrounded(raw_ci)} |")
        payload["same_repo"][kind]["calib_difference"] = {"compressor": comp_ci, "raw": raw_ci, "intersection_n": len(rows)}
    lines += same_unrounded
    lines += pair_lines
    lines += pair_raw

    lines += ["", "## Part 3: compressor intervals on the three newer domains", "", "Read from `domain_spectrum/{autocompressor,icae}/summary.json`; not recomputed here.", ""]
    lines += ["| Decoder | Domain | N | Δ_total | Δ_calib | Δ_content | CI low > 0 |", "|---|---|---:|---:|---:|---:|---|"]
    task3_raw = ["", "Unrounded:", "", "| Decoder | Domain | Δ_total | Δ_calib | Δ_content |", "|---|---|---|---|---|"]
    for kind in ("autocompressor", "icae"):
        blob = json.loads((SPEC / kind / "summary.json").read_text(encoding="utf-8"))
        for domain in ("repo", "calls", "gsm"):
            cell = blob[domain]["decomposition"]
            flags = " / ".join(
                "yes" if positive(cell[name]) else "no" for name in ("delta_total", "delta_calib", "delta_content")
            )
            lines.append(
                f"| {kind} | {domain} | {cell['n']} | {fmt(cell['delta_total'])} | {fmt(cell['delta_calib'])} | {fmt(cell['delta_content'])} | {flags} |"
            )
            task3_raw.append(
                f"| {kind} | {domain} | {unrounded(cell['delta_total'])} | {unrounded(cell['delta_calib'])} | {unrounded(cell['delta_content'])} |"
            )
    lines += task3_raw

    lines += ["", "## Max absolute gap between RawRecent and the original audit Recent", "", "| Decoder | Domain | N | Max abs gap | Max abs gap vs existing FullContext |", "|---|---|---:|---:|---:|"]
    for kind in ("autocompressor", "icae"):
        for domain in DOMAINS:
            rows = read_jsonl(OUT / kind / f"{domain}.jsonl")
            gap = payload["recent_gap"][f"{kind}/{domain}"]
            full = payload["full_gap"][f"{kind}/{domain}"]
            lines.append(f"| {kind} | {domain} | {len(rows)} | {gap:.3e} | {full['max_abs']:.3e} (n={full['n']}, missing {full['missing']}) |")

    lines += ["", "## Notes and deviations", ""]
    lines += [
        "1. LoCoMo is not included.",
        "2. For SWE, prose, repository code, function calls and GSM8K, sample_id and donor id match the saved rows jsonl one by one; windows are rebuilt with the original builders and the H, R, Y token counts are checked.",
        "3. RawRecent, RawGold and RawMismatch are all recomputed here. The existing FullContext is not reused as RawGold; the table above gives its max absolute gap to the recomputed RawGold.",
        "4. For same-repository donors, the compressor Recent and Gold use RecentOnly and GoldMemory from the saved audit rows. The raw-text RawRecent and RawGold use the recomputed values from Part 1.",
        "5. The character span of a same-repository donor is the min start and max end over its token slice. AutoCompressor uses the offset mapping of its fast tokenizer; ICAE uses SentencePiece `begin`/`end` from the Mistral slow tokenizer. Half-open spans overlap only if they intersect. Adjacent Llama tokens may share a character.",
        "6. Marginal intervals use the original audit's `paired_bootstrap_ci` and `bootstrap_ratio`. The three compressor-minus-raw differences come from a separate joint resampling with seed 42; indices are shared across the three differences.",
        "7. Part 3 intervals are read directly from the earlier `summary.json`, without resampling.",
        "8. For SWE, Y is still the leading part of the target in the original window and can be shorter than 256 tokens. In the other domains Y is 256 tokens.",
        "9. Rows dropped for lack of a same-repository donor: AutoCompressor "
        + str(json.loads((OUT / "autocompressor" / "repo_samerepo_counts.json").read_text(encoding="utf-8"))["missing"])
        + ", ICAE "
        + str(json.loads((OUT / "icae" / "repo_samerepo_counts.json").read_text(encoding="utf-8"))["missing"])
        + ". Kept rows are the N in Part 2.",
    ]
    lines += ["", "## Per-sample jsonl", ""]
    for kind in ("autocompressor", "icae"):
        for domain in DOMAINS:
            lines.append(f"- `outputs/raw_decomposition/{kind}/{domain}.jsonl`")
        lines.append(f"- `outputs/raw_decomposition/{kind}/repo_samerepo.jsonl`")
    text = "\n".join(lines) + "\n"
    path = OUT / "report.md"
    path.write_text(text, encoding="utf-8")
    # Drop the per-sample columns before writing the machine summary.
    write_json(OUT / "summary.json", payload)
    print(json.dumps({"event": "report", "path": str(path)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "score-ac", "score-icae", "report", "run-all"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command in {"check", "run-all"} and args.command == "check":
        check()
        return
    if args.command in {"score-ac", "run-all"}:
        score_model("autocompressor")
    if args.command in {"score-icae", "run-all"}:
        score_model("icae")
    if args.command in {"report", "run-all"}:
        report()


if __name__ == "__main__":
    main()
