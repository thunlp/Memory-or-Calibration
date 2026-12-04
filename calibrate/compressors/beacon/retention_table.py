#!/usr/bin/env python3
"""Retention / format-bias table for Beacon, in the paper's table conventions.

rho_content = d_content / rd_content
rho_calib   = d_calib   / rd_calib
beta        = rho_calib - rho_content          (format bias)
dCalibShare = calib_share_compressor - calib_share_raw   (percentage points)

Point estimates use the full sample; 95% intervals are 10k paired bootstrap
resamples whose indices are shared across numerators and denominators.
`*_report` fields apply the t3_retention.json rules: a ratio is "not reported"
when the raw denominator's CI is not strictly positive, and the calibration-share
difference only when both total gains are significantly positive and the two
calibration shares have the same sign.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def boot_stats(values: list[float], n_boot: int = 10000, seed: int = 42) -> dict:
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        means.append(sum(values[i] for i in idx) / n)
    means.sort()
    return {"n": n, "mean": sum(values) / n,
            "ci95": [means[int(0.025 * (n_boot - 1))], means[int(0.975 * (n_boot - 1))]],
            "above_zero": bool(means[int(0.025 * (n_boot - 1))] > 0)}


def boot_ratio(num: list[float], den: list[float], n_boot: int = 10000, seed: int = 42):
    rng = random.Random(seed)
    n = len(num)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        num_m = sum(num[i] for i in idx) / n
        den_m = sum(den[i] for i in idx) / n
        vals.append((num_m, den_m))
    ratios = [a / b for a, b in vals if abs(b) > 1e-9]
    ratios.sort()
    mean = (sum(num) / n) / (sum(den) / n) if abs(sum(den)) > 1e-9 else None
    return {"mean": mean,
            "ci95": [ratios[int(0.025 * (len(ratios) - 1))], ratios[int(0.975 * (len(ratios) - 1))]] if ratios else None}


def boot_beta(num_c, den_c, num_k, den_k, n_boot: int = 10000, seed: int = 42):
    rng = random.Random(seed)
    n = len(num_c)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        c = sum(num_c[i] for i in idx)
        d_c = sum(den_c[i] for i in idx)
        k = sum(num_k[i] for i in idx)
        d_k = sum(den_k[i] for i in idx)
        if abs(d_c) > 1e-9 and abs(d_k) > 1e-9:
            vals.append(c / d_c - k / d_k)
    vals.sort()
    if not vals:
        return {"mean": None, "ci95": None}
    # Point estimate on the full sample; the CI comes from the shared resamples.
    if abs(sum(den_c)) <= 1e-9 or abs(sum(den_k)) <= 1e-9:
        point = None  # undefined on the full sample: the report fields say "not reported"
    else:
        point = sum(num_c) / sum(den_c) - sum(num_k) / sum(den_k)
    return {"mean": point,
            "ci95": [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]]}


def boot_share_diff(dcal, dtot, rdcal, rdtot, n_boot: int = 10000, seed: int = 42):
    rng = random.Random(seed)
    n = len(dcal)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        a = sum(dcal[i] for i in idx)
        b = sum(dtot[i] for i in idx)
        c = sum(rdcal[i] for i in idx)
        d = sum(rdtot[i] for i in idx)
        if abs(b) > 1e-9 and abs(d) > 1e-9:
            vals.append((a / b - c / d) * 100.0)
    vals.sort()
    if not vals:
        return {"mean": None, "ci95": None}
    # Point estimate on the full sample; the CI comes from the shared resamples.
    if abs(sum(dtot)) <= 1e-9 or abs(sum(rdtot)) <= 1e-9:
        point = None  # undefined on the full sample: the report fields say "not reported"
    else:
        point = (sum(dcal) / sum(dtot) - sum(rdcal) / sum(rdtot)) * 100.0
    return {"mean": point,
            "ci95": [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]]}


NOT_REPORTED_DEN = "not reported (denominator not significantly positive)"


def ratio_report(entry: dict, den: dict, num: dict) -> str:
    """Same rule as t3_retention.json: report only if the raw denominator's CI > 0."""
    if not den["above_zero"] or entry.get("mean") is None:
        return NOT_REPORTED_DEN
    lo, hi = entry["ci95"]
    text = f"{entry['mean']:.3f} [{lo:.3f}, {hi:.3f}]"
    if num["mean"] < 0:
        text += " (negative numerator)"
    return text


def beta_report(entry: dict, raw_calib: dict, raw_content: dict) -> str:
    if not (raw_calib["above_zero"] and raw_content["above_zero"]) or entry.get("mean") is None:
        return "not reported (a retention denominator is not significantly positive)"
    lo, hi = entry["ci95"]
    return f"{entry['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def share_diff_report(entry: dict, d_total: dict, raw_total: dict,
                      d_calib: dict, raw_calib: dict) -> str:
    """Shares are read as shares of a gain only when both total gains are
    significantly positive and the two calibration shares have the same sign."""
    if not (d_total["above_zero"] and raw_total["above_zero"]) or entry.get("mean") is None:
        return "not reported (total gain not significantly positive)"
    if (d_calib["mean"] / d_total["mean"]) * (raw_calib["mean"] / raw_total["mean"]) < 0:
        return "not reported (raw and compressed calibration shares have opposite signs)"
    lo, hi = entry["ci95"]
    return f"{entry['mean']:+.1f} [{lo:+.1f}, {hi:+.1f}] pp"


def fmt(entry, digits=2, pp=False):
    if not entry or entry.get("mean") is None:
        return "—"
    mean = entry["mean"]
    lo, hi = entry["ci95"]
    bold = "**" if (lo > 0) or (hi < 0) else ""
    return f"{bold}{mean:+.{digits}f}{bold} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--ratios", default="8,16")
    args = parser.parse_args()
    ratios = [int(x) for x in args.ratios.split(",") if x]
    table_rows = []
    raw_rows = []
    payload = {}
    for path in sorted(args.audit_dir.glob("per_sample_*.jsonl")):
        setting = path.stem.replace("per_sample_", "")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        usable = [r for r in rows if all(r["nll"].get(k) is not None
                                         for k in ("Recent", "Full", "RawRecent", "RawGold", "RawMismatch"))]
        rrecent = [float(r["nll"]["RawRecent"]) for r in usable]
        rgold = [float(r["nll"]["RawGold"]) for r in usable]
        rmis = [float(r["nll"]["RawMismatch"]) for r in usable]
        rd_total = boot_stats([a - b for a, b in zip(rrecent, rgold)])
        rd_calib = boot_stats([a - b for a, b in zip(rrecent, rmis)])
        rd_content = boot_stats([a - b for a, b in zip(rmis, rgold)])
        raw_rows.append((setting, len(usable),
                         sum(rrecent) / len(rrecent), sum(rgold) / len(rgold), sum(rmis) / len(rmis),
                         rd_total, rd_calib, rd_content))
        payload[setting] = {"n": len(usable),
                            "raw": {"delta_total": rd_total, "delta_calib": rd_calib, "delta_content": rd_content},
                            "per_ratio": {}}
        for ratio in ratios:
            sub = [r for r in usable if r["nll"].get(f"Gold@{ratio}") is not None
                   and r["nll"].get(f"Mismatch@{ratio}") is not None]
            if not sub:
                continue
            recent = [float(r["nll"]["Recent"]) for r in sub]
            gold = [float(r["nll"][f"Gold@{ratio}"]) for r in sub]
            mis = [float(r["nll"][f"Mismatch@{ratio}"]) for r in sub]
            rg = [float(r["nll"]["RawGold"]) for r in sub]
            rm = [float(r["nll"]["RawMismatch"]) for r in sub]
            rr = [float(r["nll"]["RawRecent"]) for r in sub]
            d_total = [a - b for a, b in zip(recent, gold)]
            d_calib = [a - b for a, b in zip(recent, mis)]
            d_content = [a - b for a, b in zip(mis, gold)]
            rdt = [a - b for a, b in zip(rr, rg)]
            rdc = [a - b for a, b in zip(rr, rm)]
            rdk = [a - b for a, b in zip(rm, rg)]
            rho_c = boot_ratio(d_content, rdk)
            rho_k = boot_ratio(d_calib, rdc)
            beta = boot_beta(d_calib, rdc, d_content, rdk)
            dshare = boot_share_diff(d_calib, d_total, rdc, rdt)
            rd_calib_sub = boot_stats(rdc)
            rd_content_sub = boot_stats(rdk)
            rd_total_sub = boot_stats(rdt)
            dt_stats, dc_stats, dk_stats = boot_stats(d_total), boot_stats(d_calib), boot_stats(d_content)
            block = {
                "n": len(sub),
                "delta_total": dt_stats,
                "delta_calib": dc_stats,
                "delta_content": dk_stats,
                "raw_delta_total": rd_total_sub,
                "raw_delta_calib": rd_calib_sub,
                "raw_delta_content": rd_content_sub,
                "rho_content": rho_c,
                "rho_calib": rho_k,
                "beta": beta,
                "delta_calib_share_pp": dshare,
                "gold_minus_full": boot_stats([g - float(r["nll"]["Full"]) for g, r in zip(gold, sub)]),
                "rho_content_report": ratio_report(rho_c, rd_content_sub, dk_stats),
                "rho_calib_report": ratio_report(rho_k, rd_calib_sub, dc_stats),
                "beta_report": beta_report(beta, rd_calib_sub, rd_content_sub),
                "delta_calib_share_pp_report": share_diff_report(dshare, dt_stats, rd_total_sub,
                                                                 dc_stats, rd_calib_sub),
            }
            payload[setting]["per_ratio"][str(ratio)] = block
            table_rows.append(f"| {setting} | {ratio} | {len(sub)} | {block['rho_content_report']} | "
                              f"{block['rho_calib_report']} | {block['beta_report']} | "
                              f"{block['delta_calib_share_pp_report']} |")
    print("| Cell | ratio | n | Content ret. (ρ_content) | Calib. ret. (ρ_calib) | Format bias (β) | Δ Calib. share (pp) |")
    print("|---|---:|---:|---|---|---|---|")
    for row in table_rows:
        print(row)
    print()
    print("| Cell | n | RawRecent | RawGold | RawMismatch | raw Δ_total | raw Δ_calib | raw Δ_content |")
    print("|---|---:|---:|---:|---:|---|---|---|")
    for setting, n, a, b, c, dt, dc, dk in raw_rows:
        print(f"| {setting} | {n} | {a:.3f} | {b:.3f} | {c:.3f} | {fmt(dt)} | {fmt(dc)} | {fmt(dk)} |")
    (args.audit_dir / "retention_table.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
