#!/usr/bin/env python3
"""Retention-rate CIs from raw decomposition, and Q-Former raw-text scoring."""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_public_autocompressor import _ci_bounds, bootstrap_ratio  # noqa: E402
from audit_metrics import paired_bootstrap_ci  # noqa: E402

_os = __import__("os"); MOC_ROOT = _os.environ.get("MOC_ROOT", _os.path.expanduser("~/moc_workspace"))  # see docs/env.md
OUT = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/retention_and_qformer_raw")
RAW = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/raw_decomposition")
PUB = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/public_compressor_audit")
SPEC = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/domain_spectrum")
DRIFT = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/qformer_drift/donor_drift")
CACHE = Path(f"{MOC_ROOT}/omni-agent-memory/outputs/phase1_v2eval11_shared_v4_32k/samples_v4.pt")
MODEL = Path(f"{MOC_ROOT}/omni-agent-memory/models/MiniCPM5-2.6B-step50-hf.chat_template_v1.2.0")
N_BOOT = 10000
SEED = 42
RECENT_TOL = 1e-4

CELLS: list[tuple[str, str, Path, Path | None]] = [
    ("autocompressor", "swe", PUB / "autocompressor_llama2_7b/rows_swe_1a_r512.jsonl", RAW / "autocompressor/swe.jsonl"),
    ("autocompressor", "prose", PUB / "autocompressor_llama2_7b/rows_compact_s1_r512.jsonl", RAW / "autocompressor/prose.jsonl"),
    ("autocompressor", "repo", SPEC / "autocompressor/rows_repo_h2048_r512.jsonl", RAW / "autocompressor/repo.jsonl"),
    ("autocompressor", "calls", SPEC / "autocompressor/rows_calls_h2048_r512.jsonl", RAW / "autocompressor/calls.jsonl"),
    ("autocompressor", "gsm", SPEC / "autocompressor/rows_gsm_h2048_r512.jsonl", RAW / "autocompressor/gsm.jsonl"),
    ("icae", "swe", PUB / "icae_mistral_7b/rows_swe_1a_r512.jsonl", RAW / "icae/swe.jsonl"),
    ("icae", "prose", PUB / "icae_mistral_7b/rows_compact_s1_r512.jsonl", RAW / "icae/prose.jsonl"),
    ("icae", "repo", SPEC / "icae/rows_repo_h2048_r512.jsonl", RAW / "icae/repo.jsonl"),
    ("icae", "calls", SPEC / "icae/rows_calls_h2048_r512.jsonl", RAW / "icae/calls.jsonl"),
    ("icae", "gsm", SPEC / "icae/rows_gsm_h2048_r512.jsonl", RAW / "icae/gsm.jsonl"),
    ("icae_ft", "swe", PUB / "icae_mistral_7b_ft/rows_swe_1a_r512.jsonl", RAW / "icae/swe.jsonl"),
    ("icae_ft", "prose", PUB / "icae_mistral_7b_ft/rows_compact_s1_r512.jsonl", RAW / "icae/prose.jsonl"),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def positive(ci: dict[str, Any]) -> bool:
    return ci.get("mean") is not None and float(ci["ci_low"]) > 0.0


def per_sample_deltas(
    comp_rows: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
) -> tuple[list[float], list[float], list[float], list[float]]:
    if len(comp_rows) != len(raw_rows):
        raise RuntimeError("compressor and raw row counts differ")
    comp_c, comp_k, raw_c, raw_k = [], [], [], []
    for comp, raw in zip(comp_rows, raw_rows):
        if comp["sample_id"] != raw["sample_id"]:
            raise RuntimeError(f"sample_id mismatch {comp['sample_id']} vs {raw['sample_id']}")
        cn = comp["nll"]
        comp_k.append(float(cn["RecentOnly"]) - float(cn["MismatchMemory"]))
        comp_c.append(float(cn["MismatchMemory"]) - float(cn["GoldMemory"]))
        raw_k.append(float(raw["raw_recent"]) - float(raw["raw_mismatch"]))
        raw_c.append(float(raw["raw_mismatch"]) - float(raw["raw_gold"]))
    return comp_c, comp_k, raw_c, raw_k


def retention_row(
    decoder: str,
    domain: str,
    comp_rows: list[dict[str, Any]],
    raw_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    comp_c, comp_k, raw_c, raw_k = per_sample_deltas(comp_rows, raw_rows)
    n = len(comp_rows)
    comp_ci = paired_bootstrap_ci(comp_c)
    comp_ki = paired_bootstrap_ci(comp_k)
    raw_ci = paired_bootstrap_ci(raw_c)
    raw_ki = paired_bootstrap_ci(raw_k)
    content_ratio = bootstrap_ratio(comp_c, raw_c)
    calib_ratio = bootstrap_ratio(comp_k, raw_k)
    return {
        "decoder": decoder,
        "domain": domain,
        "n": n,
        "compressor_delta_content": comp_ci,
        "compressor_delta_calib": comp_ki,
        "raw_delta_content": raw_ci,
        "raw_delta_calib": raw_ki,
        "content_retention": content_ratio if positive(raw_ci) else None,
        "calib_retention": calib_ratio if positive(raw_ki) else None,
        "content_retention_report": fmt_ratio(content_ratio, positive(raw_ci)),
        "calib_retention_report": fmt_ratio(calib_ratio, positive(raw_ki), comp_ki),
    }


def fmt_ratio(ratio: dict[str, Any], denom_ok: bool, comp_calib: dict[str, Any] | None = None) -> str:
    if not denom_ok or ratio.get("mean") is None:
        return "not reported (denominator not significantly positive)"
    text = f"{ratio['mean']:.3f} [{ratio['ci_low']:.3f}, {ratio['ci_high']:.3f}]"
    if comp_calib is not None and float(comp_calib["mean"]) < 0:
        text += " (negative numerator)"
    return text


def fmt_ci(ci: dict[str, Any], digits: int = 3) -> str:
    return f"{ci['mean']:.{digits}f} [{ci['ci_low']:.{digits}f}, {ci['ci_high']:.{digits}f}]"


def unrounded(ci: dict[str, Any]) -> str:
    return f"{ci['mean']:.12f} [{ci['ci_low']:.12f}, {ci['ci_high']:.12f}]"


def verify_icae_ft() -> dict[str, Any]:
    report = {}
    for domain, ft_path, raw_path in (
        ("swe", PUB / "icae_mistral_7b_ft/rows_swe_1a_r512.jsonl", RAW / "icae/swe.jsonl"),
        ("prose", PUB / "icae_mistral_7b_ft/rows_compact_s1_r512.jsonl", RAW / "icae/prose.jsonl"),
    ):
        ft = read_jsonl(ft_path)
        raw = read_jsonl(raw_path)
        ids_ft = [r["sample_id"] for r in ft]
        ids_raw = [r["sample_id"] for r in raw]
        donor_bad = [
            (a, b) for a, b in zip(ft, raw) if a["partner_sample_id"] != b["donor_id"]
        ][:3]
        recent_gap = max(abs(float(a["nll"]["RecentOnly"]) - float(b["raw_recent"])) for a, b in zip(ft, raw))
        report[domain] = {
            "n_ft": len(ft),
            "n_raw": len(raw),
            "ids_match": ids_ft == ids_raw,
            "donor_mismatch": len([1 for a, b in zip(ft, raw) if a["partner_sample_id"] != b["donor_id"]]),
            "recent_max_abs_gap": recent_gap,
            "donor_examples": donor_bad,
        }
        if ids_ft != ids_raw or recent_gap > RECENT_TOL:
            raise RuntimeError(f"ICAE-FT {domain} alignment failed: {report[domain]}")
    write_json(OUT / "icae_ft_alignment.json", report)
    return report


def task1() -> list[dict[str, Any]]:
    verify_icae_ft()
    rows = []
    for decoder, domain, comp_path, raw_path in CELLS:
        assert raw_path is not None
        comp = read_jsonl(comp_path)
        raw = read_jsonl(raw_path)
        if [r["sample_id"] for r in comp] != [r["sample_id"] for r in raw]:
            raise RuntimeError(f"{decoder}/{domain} sample order mismatch")
        row = retention_row(decoder, domain, comp, raw)
        rows.append(row)
        print(json.dumps({"event": "retention", "decoder": decoder, "domain": domain, "n": row["n"]}), flush=True)
    write_json(OUT / "task1_retention.json", rows)
    return rows


def qformer_feasibility() -> dict[str, Any]:
    cfg = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    blob = torch.load(CACHE, map_location="cpu", weights_only=False)
    val = blob["samples"]["val"]
    stats = {"old": [], "recent": [], "target": [], "sum": [], "full_plus_y": []}
    for sample in val:
        o = int(sample["old_ids"].numel())
        r = int(sample["recent_ids"].numel())
        y = int(sample["target_ids"].numel())
        stats["old"].append(o)
        stats["recent"].append(r)
        stats["target"].append(y)
        stats["sum"].append(o + r + y)
        stats["full_plus_y"].append(int(sample["full_raw_ids"].numel()) + y)
    payload = {
        "model_path": str(MODEL),
        "max_position_embeddings": int(cfg["max_position_embeddings"]),
        "rope_theta": float(cfg["rope_theta"]),
        "rope_scaling": cfg.get("rope_scaling"),
        "cache_old_budget": int(blob["fingerprint"]["old_tokens"]),
        "cache_recent_budget": int(blob["fingerprint"]["recent_tokens"]),
        "cache_target_budget": int(blob["fingerprint"]["target_tokens"]),
        "n_val": len(val),
        "max_old": max(stats["old"]),
        "max_recent": max(stats["recent"]),
        "max_target": max(stats["target"]),
        "max_old_plus_recent_plus_target": max(stats["sum"]),
        "max_full_raw_plus_target": max(stats["full_plus_y"]),
        "fits_without_extrapolation": max(stats["sum"]) <= int(cfg["max_position_embeddings"]),
        "template_path": str(MODEL / "chat_template.jinja"),
    }
    write_json(OUT / "qformer_feasibility.json", payload)
    return payload


def parse_org_repo(instance_id: str) -> tuple[str, str]:
    """SWE ``instance_id`` is ``org__repo__…`` (org/repo encoding)."""
    text = str(instance_id)
    if text.startswith("instance_"):
        text = text[len("instance_") :]
    parts = text.split("__")
    org = parts[0] if parts else ""
    repo = parts[1] if len(parts) > 1 else ""
    return org, repo


def org_repo_key(instance_id: str) -> str:
    org, repo = parse_org_repo(instance_id)
    return f"{org}/{repo}" if repo else org


def org_key(instance_id: str) -> str:
    return parse_org_repo(instance_id)[0]


def bootstrap_retention_gap(
    comp_c: Sequence[float],
    comp_k: Sequence[float],
    raw_c: Sequence[float],
    raw_k: Sequence[float],
) -> dict[str, Any]:
    """Paired bootstrap CI of (calib retention − content retention) with shared resamples."""
    width = len(comp_c)
    if width != len(comp_k) or width != len(raw_c) or width != len(raw_k) or width == 0:
        return {"n": width, "mean": None, "ci_low": None, "ci_high": None, "n_defined": 0}
    if sum(raw_c) == 0.0 or sum(raw_k) == 0.0:
        return {"n": width, "mean": None, "ci_low": None, "ci_high": None, "n_defined": 0}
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
    if not draws:
        return {"n": width, "mean": point, "ci_low": None, "ci_high": None, "n_defined": 0}
    low, high = _ci_bounds(draws)
    return {"n": width, "mean": point, "ci_low": low, "ci_high": high, "n_defined": len(draws)}


def fmt_gap(gap: dict[str, Any]) -> str:
    if gap.get("mean") is None or gap.get("ci_low") is None:
        return "not reported"
    return f"{gap['mean']:.3f} [{gap['ci_low']:.3f}, {gap['ci_high']:.3f}]"


def retention_gaps_from_files() -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    for decoder, domain, comp_path, raw_path in CELLS:
        assert raw_path is not None
        comp_c, comp_k, raw_c, raw_k = per_sample_deltas(read_jsonl(comp_path), read_jsonl(raw_path))
        content_ratio = bootstrap_ratio(comp_c, raw_c)
        calib_ratio = bootstrap_ratio(comp_k, raw_k)
        gap = bootstrap_retention_gap(comp_c, comp_k, raw_c, raw_k)
        rows_out.append(
            {
                "decoder": decoder,
                "domain": domain,
                "n": len(comp_c),
                "content_retention": content_ratio,
                "calib_retention": calib_ratio,
                "retention_gap": gap,
                "gap_report": fmt_gap(gap)
                if positive(paired_bootstrap_ci(raw_c)) and positive(paired_bootstrap_ci(raw_k))
                else "not reported (denominator not significantly positive)",
            }
        )
    qpath = OUT / "qformer" / "swe.jsonl"
    if qpath.is_file():
        qrows = read_jsonl(qpath)
        comp_c = [float(r["audit_mismatch"]) - float(r["audit_gold"]) for r in qrows]
        comp_k = [float(r["audit_recent"]) - float(r["audit_mismatch"]) for r in qrows]
        raw_c = [float(r["raw_mismatch"]) - float(r["raw_gold"]) for r in qrows]
        raw_k = [float(r["raw_recent"]) - float(r["raw_mismatch"]) for r in qrows]
        gap = bootstrap_retention_gap(comp_c, comp_k, raw_c, raw_k)
        rows_out.append(
            {
                "decoder": "qformer",
                "domain": "swe",
                "n": len(qrows),
                "content_retention": bootstrap_ratio(comp_c, raw_c),
                "calib_retention": bootstrap_ratio(comp_k, raw_k),
                "retention_gap": gap,
                "gap_report": fmt_gap(gap)
                if positive(paired_bootstrap_ci(raw_c)) and positive(paired_bootstrap_ci(raw_k))
                else "not reported (denominator not significantly positive)",
            }
        )
    return rows_out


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
        ca = cb = ta = 0.0
        cc = cd = td = 0.0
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
        "share": {
            "mean": (sum(calib_a) / sum(total_a)) - (sum(calib_b) / sum(total_b)),
            "ci_low": share_low,
            "ci_high": share_high,
            "n_defined": len(share_draws),
        },
    }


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


def masked_ce(logits: torch.Tensor, target_ids: torch.Tensor, target_mask: torch.Tensor) -> float:
    losses = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]),
        target_ids.reshape(-1),
        reduction="none",
    ).view_as(target_ids)
    return float(((losses * target_mask).sum() / target_mask.sum().clamp_min(1)).detach())


def past_length(past: Any) -> int:
    if past is None:
        return 0
    if hasattr(past, "get_seq_length"):
        return int(past.get_seq_length())
    return int(past[0][0].shape[-2])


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


def score_qformer() -> None:
    feas = qformer_feasibility()
    if not feas["fits_without_extrapolation"]:
        write_json(OUT / "qformer_skipped.json", {"reason": "sequence longer than max_position_embeddings"})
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
    if len(drift_rows) != len(cache_by_id):
        raise RuntimeError("drift/cache size mismatch")
    out_path = OUT / "qformer" / "swe.jsonl"
    done = {r["sample_id"]: r for r in read_jsonl(out_path)} if out_path.is_file() else {}
    equiv_gaps = []
    for index, drift_row in enumerate(drift_rows):
        sid = str(drift_row["sample_id"])
        if sid in done:
            continue
        sample = cache_by_id[sid]
        donor_id = str(drift_row["conditions"]["MismatchMemory"]["mismatch_partner_sample"])
        if donor_id not in cache_by_id:
            raise RuntimeError(f"missing donor cache row {donor_id}")
        donor = cache_by_id[donor_id]
        recent = sample["recent_ids"].to(device)
        target = sample["target_ids"].to(device)
        own_old = sample["old_ids"].to(device)
        donor_old = donor["old_ids"].to(device)
        raw_recent = nll_ids(model, recent, target, device)
        ctx_gold = torch.cat((own_old, recent))
        ctx_mis = torch.cat((donor_old, recent))
        raw_gold = nll_ids(model, ctx_gold, target, device)
        raw_mismatch = nll_ids(model, ctx_mis, target, device)
        if len(equiv_gaps) < 5:
            again = nll_ids(model, ctx_gold, target, device)
            equiv_gaps.append(abs(raw_gold - again))
        comp = drift_row["conditions"]
        comp_recent = float(comp["RecentOnly"]["nll"])
        comp_gold = float(comp["MemoryA"]["1"]["nll"])
        comp_mismatch = float(comp["MismatchMemory"]["nll"])
        audit_full = float(comp["FullRawWindow"]["nll"])
        record = {
            "sample_id": sid,
            "donor_id": str(donor["sample_id"]),
            "instance_id": sample.get("instance_id"),
            "y_tokens": int(target.numel()),
            "old_tokens": int(own_old.numel()),
            "recent_tokens": int(recent.numel()),
            "raw_recent": raw_recent,
            "raw_gold": raw_gold,
            "raw_mismatch": raw_mismatch,
            "audit_recent": comp_recent,
            "audit_gold": comp_gold,
            "audit_mismatch": comp_mismatch,
            "audit_full_raw_window": audit_full,
        }
        append_jsonl(out_path, record)
        done[sid] = record
        if index % 8 == 0:
            print(json.dumps({"event": "qformer_raw", "done": index + 1, "n": len(drift_rows)}), flush=True)
        del recent, target, own_old, donor_old
        if device.type == "cuda":
            torch.cuda.empty_cache()
    recent_gap = max(abs(float(r["raw_recent"]) - float(r["audit_recent"])) for r in done.values())
    if recent_gap > RECENT_TOL:
        raise RuntimeError(f"RawRecent gap {recent_gap}")
    full_gap = max(abs(float(r["raw_gold"]) - float(r["audit_full_raw_window"])) for r in done.values())
    write_json(
        OUT / "qformer_equiv.json",
        {"kv_vs_full_max_on_5": max(equiv_gaps) if equiv_gaps else None, "recent_max_abs_gap": recent_gap, "fullraw_vs_rawgold_max_abs_gap": full_gap},
    )
    release(model)
    report()


def release(*objs: Any) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def stratified_shares(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_sid = {str(r["sample_id"]): r for r in rows}
    cross_idx: list[int] = []
    same_idx: list[int] = []
    for index, row in enumerate(rows):
        donor = by_sid.get(str(row["donor_id"]))
        if donor is None:
            raise RuntimeError(f"missing donor row {row['donor_id']}")
        if org_key(row["instance_id"]) == org_key(donor["instance_id"]):
            same_idx.append(index)
        else:
            cross_idx.append(index)
    rule = (
        "SWE instance_id is org__repo__… (org/repo encoding); "
        "same vs cross repo is decided by whether the sample and its mismatch donor (donor_id) share the org segment split('__')[0]"
    )
    out = {"same_repo_n": len(same_idx), "cross_repo_n": len(cross_idx), "repo_key_rule": rule}
    for name, idxs in (("cross_repo", cross_idx), ("same_repo", same_idx)):
        subset = [rows[i] for i in idxs]
        calib = [float(r["raw_recent"]) - float(r["raw_mismatch"]) for r in subset]
        gold = [float(r["raw_gold"]) for r in subset]
        recent = [float(r["raw_recent"]) for r in subset]
        mismatch = [float(r["raw_mismatch"]) for r in subset]
        summary = arm_summary(recent, gold, mismatch)
        out[name] = {
            "n": summary["n"],
            "share_calib": summary["share_calib"],
            "delta_total": summary["delta_total"],
            "report_share": "share not reported" if not positive(summary["delta_total"]) else fmt_ci(summary["share_calib"]),
        }
    return out


def report() -> None:
    lines = [
        "# Retention intervals and Q-Former raw-text arm",
        "",
        "Statistics: 10,000 paired bootstrap resamples, seed 42, quantile indices `int(0.025*(n-1))` and `int(0.975*(n-1))`.",
        "Each retention resample uses the same indices for the compressor and raw Δ; the ratio is the quotient of the two macro means.",
        "",
        "## Part 1: retention",
        "",
        "| Decoder | Domain | N | Content retention | Calib retention | compressor Δ_content | raw Δ_content | compressor Δ_calib | raw Δ_calib |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    task1_rows = json.loads((OUT / "task1_retention.json").read_text(encoding="utf-8"))
    unrounded = ["", "Unrounded:", "", "| Decoder | Domain | Content retention | Calib retention |", "|---|---|---|---|"]
    for row in task1_rows:
        lines.append(
            f"| {row['decoder']} | {row['domain']} | {row['n']} | {row['content_retention_report']} | {row['calib_retention_report']} | "
            f"{fmt_ci(row['compressor_delta_content'])} | {fmt_ci(row['raw_delta_content'])} | {fmt_ci(row['compressor_delta_calib'])} | {fmt_ci(row['raw_delta_calib'])} |"
        )
        cr = row["content_retention"]
        kr = row["calib_retention"]
        cr_u = "not reported (denominator not significantly positive)" if cr is None else unrounded_ratio(cr)
        kr_u = "not reported (denominator not significantly positive)" if kr is None else unrounded_ratio(kr)
        unrounded.append(f"| {row['decoder']} | {row['domain']} | {cr_u} | {kr_u} |")
    lines.extend(unrounded)

    gap_rows = retention_gaps_from_files()
    write_json(OUT / "task1_retention_gaps.json", gap_rows)
    lines += [
        "",
        "## Part 1: calib retention − content retention (paired bootstrap)",
        "",
        "| Compressor | Domain | N | Calib − content retention |",
        "|---|---|---:|---:|",
    ]
    gap_unrounded = ["", "Unrounded:", "", "| Compressor | Domain | Calib − content retention |", "|---|---|---|"]
    for row in gap_rows:
        lines.append(f"| {row['decoder']} | {row['domain']} | {row['n']} | {row['gap_report']} |")
        gap = row["retention_gap"]
        if gap.get("mean") is None or row["gap_report"] == "not reported (denominator not significantly positive)":
            gap_unrounded.append(f"| {row['decoder']} | {row['domain']} | not reported |")
        else:
            gap_unrounded.append(
                f"| {row['decoder']} | {row['domain']} | {gap['mean']:.12f} [{gap['ci_low']:.12f}, {gap['ci_high']:.12f}] |"
            )
    lines.extend(gap_unrounded)

    feas = json.loads((OUT / "qformer_feasibility.json").read_text(encoding="utf-8"))
    lines += [
        "",
        "## Part 2: feasibility",
        "",
        f"- `max_position_embeddings` = {feas['max_position_embeddings']}",
        f"- `rope_scaling` = {json.dumps(feas['rope_scaling'])}",
        f"- `rope_theta` = {feas['rope_theta']}",
        f"- Cache budgets: old={feas['cache_old_budget']}, recent={feas['cache_recent_budget']}, target={feas['cache_target_budget']}",
        f"- Observed max old+recent+target = {feas['max_old_plus_recent_plus_target']}",
        f"- Observed max full_raw+target = {feas['max_full_raw_plus_target']}",
        f"- Verdict: {'runnable' if feas['fits_without_extrapolation'] else 'does not fit; scoring skipped'}",
        "",
    ]
    qpath = OUT / "qformer" / "swe.jsonl"
    if qpath.is_file() and len(read_jsonl(qpath)) == feas["n_val"]:
        rows = read_jsonl(qpath)
        equiv = json.loads((OUT / "qformer_equiv.json").read_text(encoding="utf-8"))
        lines += [
            "Chat template: loads `chat_template.jinja`, `apply_chat_template(..., enable_thinking=False)`; "
            "the RawGold context is `concat(old_ids, recent_ids)`, followed by `target_ids` in one forward pass; "
            "this differs from `full_raw_ids` of `FullRawWindow` in the drift audit.",
            "",
            f"Concatenation format: each field is the token id sequence rendered by the chat template (see `unit_data._render_messages` / `_render_complete_target`).",
            "",
            "## Part 2: Q-Former main table",
            "",
            "| Version | N | raw Δ_total | raw Δ_calib | raw Δ_content | raw calib share |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        raw = arm_summary(
            [float(r["raw_recent"]) for r in rows],
            [float(r["raw_gold"]) for r in rows],
            [float(r["raw_mismatch"]) for r in rows],
        )
        comp = arm_summary(
            [float(r["audit_recent"]) for r in rows],
            [float(r["audit_gold"]) for r in rows],
            [float(r["audit_mismatch"]) for r in rows],
        )
        comp_c = [float(r["audit_mismatch"]) - float(r["audit_gold"]) for r in rows]
        comp_k = [float(r["audit_recent"]) - float(r["audit_mismatch"]) for r in rows]
        raw_c = [float(r["raw_mismatch"]) - float(r["raw_gold"]) for r in rows]
        raw_k = [float(r["raw_recent"]) - float(r["raw_mismatch"]) for r in rows]
        raw_ci = paired_bootstrap_ci(raw_c)
        raw_ki = paired_bootstrap_ci(raw_k)
        content_ret = bootstrap_ratio(comp_c, raw_c) if positive(raw_ci) else None
        calib_ret = bootstrap_ratio(comp_k, raw_k) if positive(raw_ki) else None
        diffs = joint_diffs(
            comp["columns"]["calib"], comp["columns"]["content"], comp["columns"]["total"],
            raw["columns"]["calib"], raw["columns"]["content"], raw["columns"]["total"],
        )
        share_raw = "share not reported" if not (positive(comp["delta_total"]) and positive(raw["delta_total"])) else fmt_ci(diffs["share"])
        for name, summary in (("raw", raw), ("compressor (Q-Former MemoryA n=1)", comp)):
            share = "share not reported" if not positive(summary["delta_total"]) else fmt_ci(summary["share_calib"])
            lines.append(
                f"| {name} | {summary['n']} | {fmt_ci(summary['delta_total'])} | {fmt_ci(summary['delta_calib'])} | {fmt_ci(summary['delta_content'])} | {share} |"
            )
        lines += [
            "",
            "| Quantity | Value |",
            "|---|---|",
            f"| Δ_calib diff | {fmt_ci(diffs['delta_calib'])} |",
            f"| Δ_content diff | {fmt_ci(diffs['delta_content'])} |",
            f"| calib share diff | {share_raw} |",
            f"| Content retention | {fmt_ratio(content_ret, positive(raw_ci)) if content_ret else 'not reported (denominator not significantly positive)'} |",
            f"| Calib retention | {fmt_ratio(calib_ret, positive(raw_ki), comp['delta_calib']) if calib_ret else 'not reported (denominator not significantly positive)'} |",
        ]
        strata = stratified_shares(rows)
        lines += [
            "",
            "## Part 2: strata (same vs cross repository)",
            "",
            f"Rule: {strata['repo_key_rule']}. N: cross {strata['cross_repo_n']}, same {strata['same_repo_n']}.",
            "",
            "| Stratum | N | raw calib share |",
            "|---|---:|---:|",
        ]
        for key in ("cross_repo", "same_repo"):
            lines.append(f"| {key} | {strata[key]['n']} | {strata[key]['report_share']} |")

        lines += [
            "",
            "## Consistency checks",
            "",
            f"| Item | Max abs gap |",
            "|---|---:|",
            f"| RawRecent vs Q-Former RecentOnly | {equiv['recent_max_abs_gap']:.3e} |",
            f"| RawGold vs FullRawWindow | {equiv['fullraw_vs_rawgold_max_abs_gap']:.3e} |",
            f"| Max gap between repeated forwards (5 samples) | {equiv['kv_vs_full_max_on_5']:.3e} |",
        ]
        ft_align = json.loads((OUT / "icae_ft_alignment.json").read_text(encoding="utf-8"))
        for domain, blob in ft_align.items():
            lines.append(f"| ICAE-FT {domain} Recent vs raw Recent | {blob['recent_max_abs_gap']:.3e} |")

    lines += [
        "",
        "## Notes and deviations",
        "1. The raw-text arms for instruction-tuned ICAE reuse `raw_decomposition/icae/{swe,prose}.jsonl` (same decoder as the pretrained version).",
        "2. Retention on repository code uses the cross-repository donor rows (not the same-repository subset).",
        "3. The Q-Former compressor arms are RecentOnly / MemoryA depth=1 / MismatchMemory from `donor_drift/samples.jsonl`.",
        "4. Q-Former RawGold uses `old_ids+recent_ids`, not `full_raw_ids` from FullRawWindow.",
        "5. Q-Former raw-text scoring follows the drift audit: `scoring._condition_nll_from_ids`, `logits_to_keep=|Y|+1`, fp32 CE.",
        "6. The model is loaded with `flash_attention_2` and `device_map={\"\": cuda:0}`.",
        "7. Equivalence check: max gap between two consecutive `_condition_nll_from_ids` calls on the same sample.",
        "8. Part 1 does not modify any file in existing result directories.",
        "",
        "## Per-sample jsonl",
        "- `outputs/retention_and_qformer_raw/qformer/swe.jsonl` (if scored)",
        "",
    ]
    path = OUT / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"event": "report", "path": str(path)}), flush=True)


def unrounded_ratio(ratio: dict[str, Any]) -> str:
    return f"{ratio['mean']:.12f} [{ratio['ci_low']:.12f}, {ratio['ci_high']:.12f}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("task1", "feasibility", "check-ft", "score-qformer", "report", "run-all"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.command == "check-ft":
        print(json.dumps(verify_icae_ft(), ensure_ascii=False), flush=True)
        return
    if args.command == "feasibility":
        print(json.dumps(qformer_feasibility(), ensure_ascii=False), flush=True)
        return
    if args.command in ("task1", "run-all"):
        qformer_feasibility()
        task1()
    if args.command == "score-qformer":
        qformer_feasibility()
        score_qformer()
        return
    if args.command == "run-all":
        feas = json.loads((OUT / "qformer_feasibility.json").read_text(encoding="utf-8"))
        if feas["fits_without_extrapolation"]:
            score_qformer()
        else:
            report()
        return
    if args.command == "task1":
        report()
        return
    if args.command == "report":
        report()


if __name__ == "__main__":
    main()