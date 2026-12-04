#!/usr/bin/env python3
"""Raw-text reference + retention rates for the Beacon audit.

For each grid and compression ratio (pairwise, same samples):
    raw_total   = RawRecent  - RawGold
    raw_calib   = RawRecent  - RawMismatch
    raw_content = RawMismatch- RawGold
    rho_content = Delta_content / raw_content
    rho_calib   = Delta_calib   / raw_calib
    rho_total   = Delta_total   / raw_total
    calib_share = Delta_calib / Delta_total
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def boot(values, n_boot=10000, seed=42):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"n": n, "mean": sum(values) / n,
            "ci95": [means[int(0.025 * (n_boot - 1))], means[int(0.975 * (n_boot - 1))]]}


def ratio_boot(num, den, n_boot=10000, seed=42):
    """Paired ratio of means (numerator and denominator paired per sample)."""
    rng = random.Random(seed)
    n = len(num)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        num_m = sum(num[i] for i in idx) / n
        den_m = sum(den[i] for i in idx) / n
        if abs(den_m) > 1e-9:
            vals.append(num_m / den_m)
    vals.sort()
    return {"n": n, "mean": (sum(num) / n) / (sum(den) / n) if abs(sum(den)) > 1e-9 else None,
            "ci95": [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]] if vals else None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--ratios", default="8,16")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    ratios = [int(x) for x in args.ratios.split(",") if x]
    report = {}
    for path in sorted(args.audit_dir.glob("per_sample_*.jsonl")):
        setting = path.stem.replace("per_sample_", "")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        usable = [
            row for row in rows
            if all(row["nll"].get(k) is not None for k in ("Recent", "Full", "RawRecent", "RawGold", "RawMismatch"))
        ]
        block = {"n": len(usable)}
        raw_recent = [float(r["nll"]["RawRecent"]) for r in usable]
        raw_gold = [float(r["nll"]["RawGold"]) for r in usable]
        raw_mis = [float(r["nll"]["RawMismatch"]) for r in usable]
        block["raw"] = {
            "nll": {"RawRecent": sum(raw_recent) / len(raw_recent),
                    "RawGold": sum(raw_gold) / len(raw_gold),
                    "RawMismatch": sum(raw_mis) / len(raw_mis)},
            "delta_total": boot([a - b for a, b in zip(raw_recent, raw_gold)]),
            "delta_calib": boot([a - b for a, b in zip(raw_recent, raw_mis)]),
            "delta_content": boot([a - b for a, b in zip(raw_mis, raw_gold)]),
        }
        block["per_ratio"] = {}
        for ratio in ratios:
            subset = [row for row in usable if row["nll"].get(f"Gold@{ratio}") is not None
                      and row["nll"].get(f"Mismatch@{ratio}") is not None]
            if not subset:
                continue
            recent = [float(r["nll"]["Recent"]) for r in subset]
            gold = [float(r["nll"][f"Gold@{ratio}"]) for r in subset]
            mis = [float(r["nll"][f"Mismatch@{ratio}"]) for r in subset]
            rgold = [float(r["nll"]["RawGold"]) for r in subset]
            rmis = [float(r["nll"]["RawMismatch"]) for r in subset]
            rrecent = [float(r["nll"]["RawRecent"]) for r in subset]
            total = [a - b for a, b in zip(recent, gold)]
            calib = [a - b for a, b in zip(recent, mis)]
            content = [a - b for a, b in zip(mis, gold)]
            raw_total = [a - b for a, b in zip(rrecent, rgold)]
            raw_calib = [a - b for a, b in zip(rrecent, rmis)]
            raw_content = [a - b for a, b in zip(rmis, rgold)]
            full = [float(r["nll"]["Full"]) for r in subset]
            block["per_ratio"][str(ratio)] = {
                "n": len(subset),
                "nll": {"Recent": sum(recent) / len(recent), "Gold": sum(gold) / len(gold),
                        "Mismatch": sum(mis) / len(mis), "Full": sum(full) / len(full)},
                "delta_total": boot(total),
                "delta_calib": boot(calib),
                "delta_content": boot(content),
                "calib_share": (sum(calib) / sum(total)) if abs(sum(total)) > 1e-9 else None,
                "rho_total": ratio_boot(total, raw_total),
                "rho_calib": ratio_boot(calib, raw_calib),
                "rho_content": ratio_boot(content, raw_content),
                "gold_minus_full": boot([g - f for g, f in zip(gold, full)]),
            }
        report[setting] = block
        print(json.dumps({"event": "retention", "setting": setting, "n": len(usable)}))
    out = args.out or (args.audit_dir / "retention.json")
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
