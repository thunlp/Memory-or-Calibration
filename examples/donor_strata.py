#!/usr/bin/env python3
"""Split SWE cells by whether the donor comes from another repository (CPU, stdlib).

Backs panel (b) of `figures/fig_donor_staircase` and the same/cross-repo
numbers in the write-up. The SWE donor rule only requires a different
trajectory; this script splits the rows afterwards by the repository prefix of
receiver and donor (`org_key`: the part of the instance id before `__`).

    python examples/donor_strata.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from calibrate.audit.decomposition import org_key  # noqa: E402

PER = ROOT / "results/per_sample"
PUBLIC = ("autocompressor", "icae_pretrained", "icae_instruct")


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _summary(triplets: list[tuple[float, float, float]]) -> dict:
    n = len(triplets)
    total = sum(r - g for r, g, _ in triplets) / n
    calib = sum(r - m for r, _, m in triplets) / n
    return {"n": n, "delta_total": total, "delta_calib": calib,
            "delta_content": total - calib, "calib_share": calib / total}


def qformer() -> dict:
    rows = _rows(PER / "qformer/donor_drift/samples.jsonl")
    instance = {row["sample_id"]: row["instance_id"] for row in rows}
    strata = defaultdict(list)
    for row in rows:
        arms = row["conditions"]
        donor = instance[arms["MismatchMemory"]["mismatch_partner_sample"]]
        key = "same" if org_key(row["instance_id"]) == org_key(donor) else "cross"
        strata[key].append((arms["RecentOnly"]["nll"], arms["MemoryA"]["1"]["nll"],
                            arms["MismatchMemory"]["nll"]))
    return {"32k_r1k": {k: _summary(v) for k, v in sorted(strata.items())}}


def public(name: str) -> dict:
    strata = defaultdict(lambda: defaultdict(list))
    for row in _rows(PER / f"public/{name}/per_sample.jsonl"):
        nll = row.get("nll") or {}
        if row.get("task") != "swe" or nll.get("MismatchMemory") is None:
            continue
        key = "same" if org_key(row["group_id"]) == org_key(row["partner_group_id"]) else "cross"
        strata[row["setting"]][key].append(
            (nll["RecentOnly"], nll["GoldMemory"], nll["MismatchMemory"]))
    return {s: {k: _summary(v) for k, v in sorted(d.items())} for s, d in sorted(strata.items())}


def main() -> dict:
    out = {"qformer": qformer(), **{name: public(name) for name in PUBLIC}}
    for model, cells in out.items():
        for setting, strata in cells.items():
            line = "  ".join(
                f"{k}: n={v['n']:3d} calib={v['delta_calib']:+.3f} "
                f"content={v['delta_content']:+.3f} share={v['calib_share']:6.1%}"
                for k, v in strata.items())
            print(f"{model:16s} {setting:8s} {line}")
    print("share = Delta_calib / Delta_total; it reads as a share only when both terms are >= 0.")
    return out


if __name__ == "__main__":
    main()
