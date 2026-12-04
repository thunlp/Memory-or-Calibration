#!/usr/bin/env python3
"""Q-Former decoder raw decomposition with history truncated to 2K tokens (tail)."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_public_autocompressor import bootstrap_ratio  # noqa: E402
from audit_metrics import paired_bootstrap_ci  # noqa: E402

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
OUT = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/qformer_raw_h2k")
BASELINE = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/retention_and_qformer_raw/qformer/swe.jsonl")
DRIFT = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/qformer_drift/donor_drift")
CACHE = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/phase1_v2eval11_shared_v4_32k/samples_v4.pt")
MODEL = Path(f"{MOC_ROOT}/omni-agent-memory/models/MiniCPM5-2.6B-step50-hf.chat_template_v1.2.0")
HISTORY = 2048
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


def tail_old(old_ids: torch.Tensor, budget: int = HISTORY) -> torch.Tensor:
    old = old_ids.view(-1).long()
    return old[-budget:] if old.numel() > budget else old


def positive(ci: dict[str, Any]) -> bool:
    return ci.get("mean") is not None and float(ci["ci_low"]) > 0.0


def fmt_ci(ci: dict[str, Any], digits: int = 3) -> str:
    return f"{ci['mean']:.{digits}f} [{ci['ci_low']:.{digits}f}, {ci['ci_high']:.{digits}f}]"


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


def nll_ids(
    model: torch.nn.Module,
    context_ids: torch.Tensor,
    target_ids: torch.Tensor,
    device: torch.device,
) -> float:
    from scoring import _condition_nll_from_ids

    context = context_ids.view(1, -1).long().to(device)
    target = target_ids.view(1, -1).long().to(device)
    context_mask = torch.ones_like(context, dtype=torch.bool)
    target_mask = torch.ones_like(target, dtype=torch.bool)
    with torch.inference_mode():
        nll, _ = _condition_nll_from_ids(
            model=model,
            context_ids=context,
            context_mask=context_mask,
            target_ids=target,
            target_mask=target_mask,
        )
    return float(nll.detach())


def release(*objs: Any) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def feasibility() -> dict[str, Any]:
    cfg = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    blob = torch.load(CACHE, map_location="cpu", weights_only=False)
    val = blob["samples"]["val"]
    stats = {"old_before": [], "old_after": [], "recent": [], "target": [], "ctx": []}
    n_clipped = 0
    for sample in val:
        o = int(sample["old_ids"].numel())
        o2 = min(o, HISTORY)
        r = int(sample["recent_ids"].numel())
        y = int(sample["target_ids"].numel())
        stats["old_before"].append(o)
        stats["old_after"].append(o2)
        stats["recent"].append(r)
        stats["target"].append(y)
        stats["ctx"].append(o2 + r + y)
        if o > HISTORY:
            n_clipped += 1
    payload = {
        "model_path": str(MODEL),
        "history_budget": HISTORY,
        "truncation": "old_ids[-2048:] when len(old)>2048 else full old",
        "cache_old_budget": int(blob["fingerprint"]["old_tokens"]),
        "n_val": len(val),
        "n_history_clipped": n_clipped,
        "n_history_unclipped": len(val) - n_clipped,
        "max_position_embeddings": int(cfg["max_position_embeddings"]),
        "max_old_plus_recent_plus_target": max(stats["ctx"]),
        "fits_without_extrapolation": max(stats["ctx"]) <= int(cfg["max_position_embeddings"]),
    }
    write_json(OUT / "feasibility.json", payload)
    return payload


def score() -> None:
    feas = feasibility()
    if not feas["fits_without_extrapolation"]:
        write_json(OUT / "skipped.json", {"reason": "context longer than max_position_embeddings"})
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from unit_data import TextUnitDataset, attach_external_chat_template

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    attach_external_chat_template(tokenizer, MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="flash_attention_2",
        device_map={"": device} if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        model = model.to(device)
    model.eval()
    dataset = TextUnitDataset(CACHE, "val")
    drift_rows = sorted(read_jsonl(DRIFT / "samples.jsonl"), key=lambda row: row["sample_id"])
    cache_by_id = {str(dataset.sample_ids[i]): dataset[i] for i in range(len(dataset))}
    out_path = OUT / "qformer" / "swe_h2k.jsonl"
    done = {r["sample_id"]: r for r in read_jsonl(out_path)} if out_path.is_file() else {}
    for index, drift_row in enumerate(drift_rows):
        sid = str(drift_row["sample_id"])
        if sid in done:
            continue
        sample = cache_by_id[sid]
        donor_id = str(drift_row["conditions"]["MismatchMemory"]["mismatch_partner_sample"])
        donor = cache_by_id[donor_id]
        recent = sample["recent_ids"].to(device)
        target = sample["target_ids"].to(device)
        own_old = tail_old(sample["old_ids"]).to(device)
        donor_old = tail_old(donor["old_ids"]).to(device)
        raw_recent = nll_ids(model, recent, target, device)
        raw_gold = nll_ids(model, torch.cat((own_old, recent)), target, device)
        raw_mismatch = nll_ids(model, torch.cat((donor_old, recent)), target, device)
        record = {
            "sample_id": sid,
            "donor_id": donor_id,
            "instance_id": sample.get("instance_id"),
            "history_budget": HISTORY,
            "old_tokens_source": int(sample["old_ids"].numel()),
            "old_tokens_used": int(own_old.numel()),
            "recent_tokens": int(recent.numel()),
            "y_tokens": int(target.numel()),
            "raw_recent": raw_recent,
            "raw_gold": raw_gold,
            "raw_mismatch": raw_mismatch,
            "audit_recent": float(drift_row["conditions"]["RecentOnly"]["nll"]),
        }
        append_jsonl(out_path, record)
        done[sid] = record
        if index % 8 == 0:
            print(json.dumps({"event": "qformer_h2k", "done": index + 1, "n": len(drift_rows)}), flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    recent_gap = max(abs(float(r["raw_recent"]) - float(r["audit_recent"])) for r in done.values())
    if recent_gap > RECENT_TOL:
        raise RuntimeError(f"RawRecent gap {recent_gap}")
    write_json(OUT / "equiv.json", {"recent_max_abs_gap": recent_gap})
    release(model)
    report()


def compare_to_baseline(h2k: list[dict[str, Any]], full: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {r["sample_id"]: r for r in full}
    if len(h2k) != len(full):
        raise RuntimeError("h2k/full length mismatch")
    calib_h, calib_f, content_h, content_f, total_h, total_f = [], [], [], [], [], []
    for row in h2k:
        base = by_id[row["sample_id"]]
        calib_h.append(float(row["raw_recent"]) - float(row["raw_mismatch"]))
        calib_f.append(float(base["raw_recent"]) - float(base["raw_mismatch"]))
        content_h.append(float(row["raw_mismatch"]) - float(row["raw_gold"]))
        content_f.append(float(base["raw_mismatch"]) - float(base["raw_gold"]))
        total_h.append(float(row["raw_recent"]) - float(row["raw_gold"]))
        total_f.append(float(base["raw_recent"]) - float(base["raw_gold"]))
    calib_diff = [a - b for a, b in zip(calib_h, calib_f)]
    content_diff = [a - b for a, b in zip(content_h, content_f)]
    total_diff = [a - b for a, b in zip(total_h, total_f)]
    return {
        "n": len(h2k),
        "delta_calib_h2k_minus_full": paired_bootstrap_ci(calib_diff),
        "delta_content_h2k_minus_full": paired_bootstrap_ci(content_diff),
        "delta_total_h2k_minus_full": paired_bootstrap_ci(total_diff),
    }


def report() -> None:
    feas = json.loads((OUT / "feasibility.json").read_text(encoding="utf-8"))
    hpath = OUT / "qformer" / "swe_h2k.jsonl"
    if not hpath.is_file() or len(read_jsonl(hpath)) != feas["n_val"]:
        feasibility()
        lines = [
            "# Q-Former raw-text decomposition (2K history)",
            "",
            f"History truncation: `old_ids[-{HISTORY}:]` (original cache budget {feas['cache_old_budget']}).",
            f"Scoring not finished: expected {feas['n_val']} rows.",
            "",
        ]
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    rows = read_jsonl(hpath)
    summary = arm_summary(
        [float(r["raw_recent"]) for r in rows],
        [float(r["raw_gold"]) for r in rows],
        [float(r["raw_mismatch"]) for r in rows],
    )
    share = "share not reported" if not positive(summary["delta_total"]) else fmt_ci(summary["share_calib"])
    equiv = json.loads((OUT / "equiv.json").read_text(encoding="utf-8")) if (OUT / "equiv.json").is_file() else {}
    lines = [
        "# Q-Former raw-text decomposition (2K history)",
        "",
        "Statistics: 10,000 paired bootstrap resamples, seed 42.",
        f"History: `old_ids[-{HISTORY}:]`; clipped {feas['n_history_clipped']} / unclipped {feas['n_history_unclipped']}.",
        "Scoring path: `scoring._condition_nll_from_ids`; RawGold = `concat(old_h2k, recent)`.",
        "",
        "## 2K raw-text decomposition",
        "",
        "| N | raw Δ_total | raw Δ_calib | raw Δ_content | raw calib share |",
        "|---:|---:|---:|---:|---:|",
        f"| {summary['n']} | {fmt_ci(summary['delta_total'])} | {fmt_ci(summary['delta_calib'])} | "
        f"{fmt_ci(summary['delta_content'])} | {share} |",
        "",
    ]
    if BASELINE.is_file() and len(read_jsonl(BASELINE)) == len(rows):
        full_rows = read_jsonl(BASELINE)
        full = arm_summary(
            [float(r["raw_recent"]) for r in full_rows],
            [float(r["raw_gold"]) for r in full_rows],
            [float(r["raw_mismatch"]) for r in full_rows],
        )
        full_share = "share not reported" if not positive(full["delta_total"]) else fmt_ci(full["share_calib"])
        cmp = compare_to_baseline(rows, full_rows)
        write_json(OUT / "versus_full32k.json", {"full_summary": full, "h2k_summary": summary, "paired_diff": cmp})
        lines += [
            "## Comparison with full history (cache up to 32K)",
            "",
            f"Full-history per-sample rows: `{BASELINE}`.",
            "",
            "| Setting | N | raw Δ_total | raw Δ_calib | raw Δ_content | raw calib share |",
            "|---|---:|---:|---:|---:|---:|",
            f"| full history | {full['n']} | {fmt_ci(full['delta_total'])} | {fmt_ci(full['delta_calib'])} | "
            f"{fmt_ci(full['delta_content'])} | {full_share} |",
            f"| 2K tail | {summary['n']} | {fmt_ci(summary['delta_total'])} | {fmt_ci(summary['delta_calib'])} | "
            f"{fmt_ci(summary['delta_content'])} | {share} |",
            "",
            "| Quantity (2K − full history, paired) | Value |",
            "|---|---|",
            f"| Δ_calib | {fmt_ci(cmp['delta_calib_h2k_minus_full'])} |",
            f"| Δ_content | {fmt_ci(cmp['delta_content_h2k_minus_full'])} |",
            f"| Δ_total | {fmt_ci(cmp['delta_total_h2k_minus_full'])} |",
            "",
        ]
    if equiv:
        lines += [
            "## Consistency",
            "",
            f"Max abs gap, RawRecent vs drift RecentOnly: {equiv.get('recent_max_abs_gap', 0):.3e}.",
            "",
        ]
    lines += [
        "## Per-sample rows",
        f"- `{hpath}`",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"event": "report", "path": str(OUT / "report.md")}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("feasibility", "score", "report"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "feasibility":
        print(json.dumps(feasibility(), ensure_ascii=False), flush=True)
    elif args.command == "score":
        score()
    else:
        report()


if __name__ == "__main__":
    main()