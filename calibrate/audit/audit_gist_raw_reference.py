#!/usr/bin/env python3
"""Gist Alpaca+ raw-text reference arms (validation_unseen, N=200)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_public_autocompressor import _ci_bounds, bootstrap_ratio  # noqa: E402
from audit_public_gist import GIST_ID, NUM_GIST, GistAuditor, load_recovered  # noqa: E402
from audit_public_gist_alpaca import (  # noqa: E402
    RECOVERED_DIR,
    N_SAMPLES,
    assert_checksum,
    build_windows,
    restore_llama_special_tokens,
)
from audit_public_gist import prepare_tokenizer  # noqa: E402
from audit_metrics import paired_bootstrap_ci  # noqa: E402

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
OUT = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/gist_raw_reference")
AUDIT_ROWS = Path(
    f"{MOC_ROOT}/omni-agent-memory/outputs/public_compressor_audit/gist_llama_7b_alpaca/rows_alpaca_plus.jsonl"
)
WEIGHTS = RECOVERED_DIR / "recovered_bf16.pt"
N_BOOT = 10000
SEED = 42
RECENT_TOL = 1e-4


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def positive(ci: dict[str, Any]) -> bool:
    return ci.get("mean") is not None and float(ci["ci_low"]) > 0.0


def fmt_ci(ci: dict[str, Any], digits: int = 3) -> str:
    return f"{ci['mean']:.{digits}f} [{ci['ci_low']:.{digits}f}, {ci['ci_high']:.{digits}f}]"


def unrounded(ci: dict[str, Any]) -> str:
    return f"{ci['mean']:.12f} [{ci['ci_low']:.12f}, {ci['ci_high']:.12f}]"


def fmt_ratio(ratio: dict[str, Any], denom_ok: bool, comp_calib: dict[str, Any] | None = None) -> str:
    if not denom_ok or ratio.get("mean") is None:
        return "not reported (denominator not significantly positive)"
    text = f"{ratio['mean']:.3f} [{ratio['ci_low']:.3f}, {ratio['ci_high']:.3f}]"
    if comp_calib is not None and float(comp_calib["mean"]) < 0:
        text += " (negative numerator)"
    return text


def unrounded_ratio(ratio: dict[str, Any]) -> str:
    return f"{ratio['mean']:.12f} [{ratio['ci_low']:.12f}, {ratio['ci_high']:.12f}]"


def arm_summary(recent: list[float], gold: list[float], mismatch: list[float]) -> dict[str, Any]:
    total = [a - b for a, b in zip(recent, gold)]
    calib = [a - b for a, b in zip(recent, mismatch)]
    content = [a - b for a, b in zip(mismatch, gold)]
    return {
        "n": len(recent),
        "delta_total": paired_bootstrap_ci(total),
        "delta_calib": paired_bootstrap_ci(calib),
        "delta_content": paired_bootstrap_ci(content),
        "share_calib": bootstrap_ratio(calib, total),
        "columns": {"total": total, "calib": calib, "content": content},
    }


def joint_diffs(
    calib_a: list[float],
    content_a: list[float],
    total_a: list[float],
    calib_b: list[float],
    content_b: list[float],
    total_b: list[float],
) -> dict[str, Any]:
    width = len(calib_a)
    rng = random.Random(SEED)
    share_draws, calib_draws, content_draws = [], [], []
    for _ in range(N_BOOT):
        ca = cb = ta = cc = cd = td = 0.0
        for _ in range(width):
            pick = rng.randrange(width)
            ca += calib_a[pick]
            cb += content_a[pick]
            ta += total_a[pick]
            cc += calib_b[pick]
            cd += content_b[pick]
            td += total_b[pick]
        calib_draws.append((ca - cc) / width)
        content_draws.append((cb - cd) / width)
        if ta != 0.0 and td != 0.0:
            share_draws.append(ca / ta - cc / td)
    calib_low, calib_high = _ci_bounds(calib_draws)
    content_low, content_high = _ci_bounds(content_draws)
    share_low, share_high = _ci_bounds(share_draws) if share_draws else (None, None)
    return {
        "delta_calib": {"mean": sum(calib_a) / width - sum(calib_b) / width, "ci_low": calib_low, "ci_high": calib_high},
        "delta_content": {"mean": sum(content_a) / width - sum(content_b) / width, "ci_low": content_low, "ci_high": content_high},
        "share": {"mean": (sum(calib_a) / sum(total_a)) - (sum(calib_b) / sum(total_b)), "ci_low": share_low, "ci_high": share_high},
    }


def bootstrap_retention_gap(
    comp_c: Sequence[float],
    comp_k: Sequence[float],
    raw_c: Sequence[float],
    raw_k: Sequence[float],
) -> dict[str, Any]:
    width = len(comp_c)
    if sum(raw_c) == 0.0 or sum(raw_k) == 0.0:
        return {"mean": None, "ci_low": None, "ci_high": None}
    point = sum(comp_k) / sum(raw_k) - sum(comp_c) / sum(raw_c)
    rng = random.Random(SEED)
    draws: list[float] = []
    for _ in range(N_BOOT):
        num_c = num_k = den_c = den_k = 0.0
        for _ in range(width):
            pick = rng.randrange(width)
            num_c += comp_c[pick]
            den_c += raw_c[pick]
            num_k += comp_k[pick]
            den_k += raw_k[pick]
        if den_c != 0.0 and den_k != 0.0:
            draws.append(num_k / den_k - num_c / den_c)
    low, high = _ci_bounds(draws)
    return {"mean": point, "ci_low": low, "ci_high": high}


def share_report(raw: dict[str, Any]) -> str:
    if not (positive(raw["delta_total"]) and positive(raw["delta_calib"])):
        return "share not reported"
    return fmt_ci(raw["share_calib"])


def load_context() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    audit = read_jsonl(AUDIT_ROWS)
    if len(audit) != N_SAMPLES:
        raise RuntimeError(f"audit has {len(audit)} rows, expected {N_SAMPLES}")
    tokenizer = prepare_tokenizer()
    restore_llama_special_tokens(tokenizer)
    windows, meta = build_windows(tokenizer, N_SAMPLES)
    if [w["id"] for w in windows] != [r["sample_id"] for r in audit]:
        raise RuntimeError("window ids do not match audit rows")
    by_id = {w["id"]: w for w in windows}
    return windows, audit, by_id


def token_schematic(tokenizer, window: dict[str, Any]) -> dict[str, Any]:
    """Layout of one window: span lengths only. The H/R/Y text and token ids are
    left out so that no Alpaca+ instruction is redistributed."""
    gist = torch.full((NUM_GIST,), GIST_ID, dtype=torch.long)
    history, recent, target = window["h"], window["r"], window["y"]
    full_ids = torch.cat([history, gist, recent, target]).tolist()
    pieces = []
    for label, tensor in (("H", history), ("<GIST>", gist), ("R", recent), ("Y", target)):
        piece = {"span": label, "n_tokens": int(tensor.numel())}
        if label == "<GIST>":
            piece["token_ids"] = tensor.tolist()
        pieces.append(piece)
    return {
        "sample_id": window["id"],
        "mask": "attention_mask_gist=None → ones_gist_mask (R/Y can attend to H and <GIST> positions)",
        "layout": "H | <GIST>×1 | R | Y",
        "spans": pieces,
        "full_length": len(full_ids),
    }


def score() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Gist raw reference scoring")
    assert_checksum()
    windows, audit, by_id = load_context()
    device = torch.device("cuda")
    model = load_recovered(WEIGHTS, device, torch.float32)
    auditor = GistAuditor(model, device)
    out_path = OUT / "gist" / "alpaca_plus.jsonl"
    done = {r["sample_id"]: r for r in read_jsonl(out_path)} if out_path.is_file() else {}
    gist = torch.full((NUM_GIST,), GIST_ID, dtype=torch.long)
    for index, row in enumerate(audit):
        sid = row["sample_id"]
        if sid in done:
            continue
        window = by_id[sid]
        partner = by_id[row["partner_sample_id"]]
        history, recent, target = window["h"], window["r"], window["y"]
        donor_h = partner["h"]
        raw_recent = auditor.nll(recent, target, None)
        raw_gold = auditor.nll(torch.cat([history, gist, recent]), target, None)
        raw_mismatch = auditor.nll(torch.cat([donor_h, gist, recent]), target, None)
        record = {
            "sample_id": sid,
            "donor_id": row["partner_sample_id"],
            "y_tokens": int(target.numel()),
            "h_tokens": int(history.numel()),
            "r_tokens": int(recent.numel()),
            "donor_h_tokens": int(donor_h.numel()),
            "raw_recent": raw_recent,
            "raw_gold": raw_gold,
            "raw_mismatch": raw_mismatch,
            "audit_recent": float(row["nll"]["RecentOnly"]),
            "audit_gold_mem": float(row["nll"]["GoldMemory"]),
            "audit_mismatch": float(row["nll"]["MismatchMemory"]),
            "audit_full": float(row["nll"]["FullContext"]),
        }
        append_jsonl(out_path, record)
        done[sid] = record
        if index % 10 == 0:
            print(json.dumps({"event": "gist_raw", "done": index + 1, "n": len(audit)}), flush=True)
    recent_gap = max(abs(float(r["raw_recent"]) - float(r["audit_recent"])) for r in done.values())
    full_gap = max(abs(float(r["raw_gold"]) - float(r["audit_full"])) for r in done.values())
    if recent_gap > RECENT_TOL:
        write_json(OUT / "STOP.json", {"reason": "RawRecent gap", "max_abs": recent_gap})
        raise RuntimeError(f"RawRecent gap {recent_gap} > {RECENT_TOL}")
    write_json(
        OUT / "equiv.json",
        {
            "recent_max_abs_gap": recent_gap,
            "full_max_abs_gap": full_gap,
            "full_equals_raw_gold": full_gap <= RECENT_TOL,
        },
    )
    tokenizer = prepare_tokenizer()
    restore_llama_special_tokens(tokenizer)
    write_json(OUT / "construction_sample.json", token_schematic(tokenizer, windows[0]))
    del model, auditor
    gc.collect()
    torch.cuda.empty_cache()
    report()


def report() -> None:
    path = OUT / "gist" / "alpaca_plus.jsonl"
    if not path.is_file() or len(read_jsonl(path)) != N_SAMPLES:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "report.md").write_text("# Gist raw-text reference\n\nScoring not finished.\n", encoding="utf-8")
        return
    rows = read_jsonl(path)
    audit = read_jsonl(AUDIT_ROWS)
    if [r["sample_id"] for r in rows] != [r["sample_id"] for r in audit]:
        raise RuntimeError("row order mismatch")
    raw = arm_summary(
        [float(r["raw_recent"]) for r in rows],
        [float(r["raw_gold"]) for r in rows],
        [float(r["raw_mismatch"]) for r in rows],
    )
    comp = arm_summary(
        [float(r["audit_recent"]) for r in rows],
        [float(r["audit_gold_mem"]) for r in rows],
        [float(r["audit_mismatch"]) for r in rows],
    )
    diffs = joint_diffs(
        comp["columns"]["calib"],
        comp["columns"]["content"],
        comp["columns"]["total"],
        raw["columns"]["calib"],
        raw["columns"]["content"],
        raw["columns"]["total"],
    )
    raw_ci = paired_bootstrap_ci(raw["columns"]["content"])
    raw_ki = paired_bootstrap_ci(raw["columns"]["calib"])
    comp_ci = paired_bootstrap_ci(comp["columns"]["content"])
    comp_ki = paired_bootstrap_ci(comp["columns"]["calib"])
    content_ret = bootstrap_ratio(comp["columns"]["content"], raw["columns"]["content"])
    calib_ret = bootstrap_ratio(comp["columns"]["calib"], raw["columns"]["calib"])
    gap = bootstrap_retention_gap(comp["columns"]["content"], comp["columns"]["calib"], raw["columns"]["content"], raw["columns"]["calib"])
    equiv = json.loads((OUT / "equiv.json").read_text(encoding="utf-8"))
    counts = {
        "raw_calib_negative_n": sum(1 for r in rows if float(r["raw_recent"]) - float(r["raw_mismatch"]) < 0),
        "raw_gold_better_mismatch_n": sum(1 for r in rows if float(r["raw_gold"]) < float(r["raw_mismatch"])),
        "comp_calib_negative_n": sum(1 for r in rows if float(r["audit_recent"]) - float(r["audit_mismatch"]) < 0),
        "comp_gold_better_mismatch_n": sum(1 for r in rows if float(r["audit_gold_mem"]) < float(r["audit_mismatch"])),
    }
    write_json(
        OUT / "summary.json",
        {
            "raw": raw,
            "compressor": comp,
            "joint_diff": diffs,
            "retention": {"content": content_ret, "calib": calib_ret, "preference_gap": gap},
            "counts": counts,
            "equiv": equiv,
        },
    )
    construction = {}
    if (OUT / "construction_sample.json").is_file():
        construction = json.loads((OUT / "construction_sample.json").read_text(encoding="utf-8"))
    comp_share = (
        share_report(comp)
        if positive(comp["delta_total"]) and positive(comp["delta_calib"])
        else "share not reported"
    )
    gap_cell = (
        fmt_ci(gap)
        if gap.get("mean") is not None and positive(raw_ci) and positive(raw_ki)
        else "not reported (denominator not significantly positive)"
    )
    row_raw = (
        f"| raw | {raw['n']} | {fmt_ci(raw['delta_total'])} | {fmt_ci(raw['delta_calib'])} "
        f"| {fmt_ci(raw['delta_content'])} | {share_report(raw)} |"
    )
    row_comp = (
        f"| compressor | {comp['n']} | {fmt_ci(comp['delta_total'])} | {fmt_ci(comp['delta_calib'])} "
        f"| {fmt_ci(comp['delta_content'])} | {comp_share} |"
    )
    row_dcalib = f"| Δ_calib (compressor − raw) | {fmt_ci(diffs['delta_calib'])} |"
    row_dcontent = f"| Δ_content (compressor − raw) | {fmt_ci(diffs['delta_content'])} |"
    row_cret = f"| Content retention | {fmt_ratio(content_ret, positive(raw_ci))} |"
    comp_calib_ci = comp["delta_calib"]
    row_kret = f"| Calib retention | {fmt_ratio(calib_ret, positive(raw_ki), comp_calib_ci)} |"
    row_gap = f"| Format bias (calib − content retention) | {gap_cell} |"
    ur_raw = (
        f"- raw Δ_total / Δ_calib / Δ_content: {unrounded(raw['delta_total'])} / "
        f"{unrounded(raw['delta_calib'])} / {unrounded(raw['delta_content'])}"
    )
    ur_comp = (
        f"- compressor: {unrounded(comp['delta_total'])} / {unrounded(comp['delta_calib'])} / "
        f"{unrounded(comp['delta_content'])}"
    )
    ur_diff = f"- diff: {unrounded(diffs['delta_calib'])} / {unrounded(diffs['delta_content'])}"
    ur_ret = (
        f"- retention: {unrounded_ratio(content_ret) if positive(raw_ci) else 'content not reported'}; "
        f"{unrounded_ratio(calib_ret) if positive(raw_ki) else 'calib not reported'}"
    )
    lines = [
        "# Gist raw-text reference (Alpaca+ validation_unseen)",
        "",
        "Statistics: 10,000 paired bootstrap resamples, seed 42, quantile indices `int(0.025*(n-1))` and `int(0.975*(n-1))`.",
        "Model: llama-7b-gist-1 weight diff applied to HuggingFace `huggyllama/llama-7b`; slow tokenizer; fp32 logits.",
        "",
        "## 1. Main table",
        "",
        "| Version | N | Δ_total | Δ_calib | Δ_content | calib share |",
        "|---|---:|---:|---:|---:|---:|",
        row_raw,
        row_comp,
        "",
        "| Quantity | Value |",
        "|---|---|",
        row_dcalib,
        row_dcontent,
        row_cret,
        row_kret,
        row_gap,
        "",
        "Unrounded:",
        "",
        ur_raw,
        ur_comp,
        ur_diff,
        ur_ret,
        "",
        "## 2. Consistency checks",
        "",
        f"| Item | Max abs gap |",
        "|---|---:|",
        f"| RawRecent vs audit RecentOnly | {equiv['recent_max_abs_gap']:.3e} |",
        f"| RawGold vs audit FullContext | {equiv['full_max_abs_gap']:.3e} |",
        "",
        "Audit Full arm: `nll(cat(H, <GIST>, R), Y, memory=None)`, `attention_mask_gist=None` (equivalent to `ones_gist_mask`).",
        "The audit Gold arm is the gist KV prefix (`GoldMemory`), not RawGold.",
        "",
        "## 3. Raw-text arm construction",
        "",
        "- Template: `Instruction: {instruction}\\n<GIST>\\nInput: ...\\nOutput:` (same as `audit_public_gist_alpaca.official_prompt`).",
        "- H = tokens before the gist; R = from after the gist through the Output line; Y = output + eos id 2.",
        "- RawRecent: `R+Y` only, same as audit RecentOnly.",
        "- RawGold: `H + <GIST> + R + Y`, no gist attention mask (same as FullContext).",
        "- RawMismatch: `H_donor + <GIST> + R + Y` with the donor instruction, same mask.",
        "",
    ]
    if construction:
        lines.append(f"Example sample `{construction.get('sample_id')}`: {construction.get('layout')}; mask: {construction.get('mask')}.")
        for piece in construction.get("spans", []):
            lines.append(f"- {piece['span']}: {piece['n_tokens']} tokens")
        lines.append("")
    lines += [
        "## 4. Sample counts",
        "",
        f"| Count | raw | compressor |",
        "|---|---:|---:|",
        f"| Δ_calib < 0 (Mismatch worse than Recent) | {counts['raw_calib_negative_n']} | {counts['comp_calib_negative_n']} |",
        f"| Gold NLL < Mismatch NLL | {counts['raw_gold_better_mismatch_n']} | {counts['comp_gold_better_mismatch_n']} |",
        "",
        "## 5. Notes and deviations",
        "1. The compressor Gold arm is the audit `GoldMemory` (gist KV), not `FullContext`; the raw-text Gold matches `FullContext`.",
        "2. No file under `outputs/public_compressor_audit/gist_llama_7b_alpaca/` is modified.",
        "",
        "## 6. Per-sample rows",
        f"- `{path}`",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"event": "report", "path": str(OUT / "report.md")}), flush=True)


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("score", "report", "windows"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "windows":
        _, audit, _ = load_context()
        print(json.dumps({"n_audit": len(audit)}), flush=True)
        return
    if args.command == "score":
        score()
    else:
        report()


if __name__ == "__main__":
    main()