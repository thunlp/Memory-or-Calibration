"""Small schema adapters and summary helpers for the published JSONL files."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from calibrate.stats.bootstrap import paired_bootstrap_ci


def nll_triplet(row: Mapping) -> tuple[float, float, float]:
    """Return `(recent, gold, mismatch)` from a known result schema."""
    if {"raw_recent", "raw_gold", "raw_mismatch"} <= set(row):
        return float(row["raw_recent"]), float(row["raw_gold"]), float(row["raw_mismatch"])
    if {"audit_recent", "audit_gold", "audit_mismatch"} <= set(row):
        return float(row["audit_recent"]), float(row["audit_gold"]), float(row["audit_mismatch"])
    if "conditions" in row:
        conditions = row["conditions"]
        if "MemoryA" in conditions:
            gold = conditions["MemoryA"]["1"]["nll"]
        else:
            gold = conditions["GoldMemory"]["nll"]
        return (
            float(conditions["RecentOnly"]["nll"]),
            float(gold),
            float(conditions["MismatchMemory"]["nll"]),
        )
    nll = row["nll"]
    if "Gold@8" in nll and "Mismatch@8" in nll:
        return float(nll["Recent"]), float(nll["Gold@8"]), float(nll["Mismatch@8"])
    if {"Recent", "Gold", "Mismatch"} <= set(nll):
        return float(nll["Recent"]), float(nll["Gold"]), float(nll["Mismatch"])
    return float(nll["RecentOnly"]), float(nll["GoldMemory"]), float(nll["MismatchMemory"])


def summarize_rows(rows: Iterable[Mapping]) -> dict:
    triplets = [nll_triplet(row) for row in rows]
    if not triplets:
        raise ValueError("no rows")
    recent = [x[0] for x in triplets]
    gold = [x[1] for x in triplets]
    mismatch = [x[2] for x in triplets]
    return {
        "n": len(triplets),
        "nll": {
            "recent": sum(recent) / len(recent),
            "gold": sum(gold) / len(gold),
            "mismatch": sum(mismatch) / len(mismatch),
        },
        "delta_total": paired_bootstrap_ci(a - b for a, b in zip(recent, gold)),
        "delta_calib": paired_bootstrap_ci(a - b for a, b in zip(recent, mismatch)),
        "delta_content": paired_bootstrap_ci(a - b for a, b in zip(mismatch, gold)),
    }
