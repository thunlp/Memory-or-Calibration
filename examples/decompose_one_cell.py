#!/usr/bin/env python3
"""Recompute one Table 1 cell from the shipped per-sample NLLs.

CPU only, standard library only, about one second.  The script picks a cell of
results/tables/t1_swe.json, loads the rows its `per_sample` / `selector` fields
point to, reruns the decomposition with the canonical 10k paired bootstrap
(seed 42) and prints the recomputed numbers next to the published ones.

    python examples/decompose_one_cell.py
    python examples/decompose_one_cell.py --compressor "ICAE instruct" --setting 1b_r512
    python examples/decompose_one_cell.py --compressor "Activation Beacon (ratio=8)" --setting 1a_r512
    python examples/decompose_one_cell.py --list
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # not needed after `pip install -e .`

from calibrate.audit.decomposition import identity_residual  # noqa: E402
from calibrate.stats.summary import nll_triplet, summarize_rows  # noqa: E402

TERMS = ("delta_total", "delta_calib", "delta_content")


def ci(block: dict) -> tuple[float, float]:
    """Published cells store the interval as ci95 or as ci_low/ci_high."""
    if "ci95" in block:
        return tuple(block["ci95"])
    return block["ci_low"], block["ci_high"]


def cell_key(cell: dict) -> str:
    if "setting" in cell["selector"]:
        return cell["selector"]["setting"]
    if "ratio" in cell["selector"]:  # Beacon: one file per setting
        return Path(cell["per_sample"]).stem.replace("per_sample_", "")
    return "all"  # Q-Former: a single cell


def select_rows(cell: dict) -> list[dict]:
    path = ROOT / cell["per_sample"]
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    sel = {k: v for k, v in cell["selector"].items() if k not in ("file", "ratio")}
    rows = [row for row in rows if all(row.get(k) == v for k, v in sel.items())]
    ratio = cell["selector"].get("ratio")
    if ratio is None:
        return rows
    # Beacon rows carry ratio-specific arms (Gold@8, Mismatch@8, ...); keep the
    # rows that have both and expose them as the plain Recent/Gold/Mismatch arms.
    gold, mismatch = f"Gold@{ratio}", f"Mismatch@{ratio}"
    return [
        {**row, "nll": {"Recent": row["nll"]["Recent"], "Gold": row["nll"][gold],
                        "Mismatch": row["nll"][mismatch]}}
        for row in rows
        if row["nll"].get(gold) is not None and row["nll"].get(mismatch) is not None
    ]


def share_line(total: float, calib: float, content: float) -> str:
    """Shares read as 'share of the gain' only for a positive gain with non-negative terms."""
    if total > 0 and calib >= 0 and content >= 0:
        return f"calibration share of the gain: {calib / total:.1%}"
    return (f"Delta_calib / Delta_total = {calib / total:+.3f} "
            "(not a share of the gain: Delta_total <= 0 or a term is negative)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--compressor", default="ICAE pretrained")
    parser.add_argument("--setting", default="1a_r128",
                        help="window/recent cell, e.g. 1a_r128 (see docs/data.md); 'all' for Q-Former")
    parser.add_argument("--list", action="store_true", help="list the cells this example can recompute")
    args = parser.parse_args()

    cells = json.loads((ROOT / "results/tables/t1_swe.json").read_text())["cells"]
    if args.list:
        for c in cells:
            print(f"{c['compressor']:<28} {cell_key(c):<8} n={c['n']}")
        return 0

    matches = [c for c in cells if c["compressor"] == args.compressor and cell_key(c) == args.setting]
    if not matches:
        print(f"no cell {args.compressor!r} / {args.setting!r}; try --list", file=sys.stderr)
        return 2
    cell = matches[0]

    rows = select_rows(cell)
    ours = summarize_rows(rows)
    residual = max(abs(identity_residual(*nll_triplet(row))) for row in rows)

    print(f"{cell['compressor']}  H={cell['history']}  R={cell['recent']}  n={ours['n']}")
    print(f"source: {cell['per_sample']}  selector: {json.dumps(cell['selector'])}\n")
    print(f"{'term':<14}{'recomputed':>30}{'published':>30}")
    worst = 0.0
    for term in TERMS:
        a, b = ours[term], cell[term]
        lo_a, hi_a = ci(a)
        lo_b, hi_b = ci(b)
        worst = max(worst, abs(a["mean"] - b["mean"]), abs(lo_a - lo_b), abs(hi_a - hi_b))
        print(f"{term:<14}{a['mean']:>+10.4f} [{lo_a:+.4f}, {hi_a:+.4f}]"
              f"{b['mean']:>+10.4f} [{lo_b:+.4f}, {hi_b:+.4f}]")
    print("\n" + share_line(ours["delta_total"]["mean"], ours["delta_calib"]["mean"],
                            ours["delta_content"]["mean"]))
    print(f"max per-row identity residual: {residual:.1e}  (total = calib + content)")
    print(f"max |recomputed - published|: {worst:.1e}")
    return 0 if worst < 1e-9 and ours["n"] == cell["n"] else 1


if __name__ == "__main__":
    sys.exit(main())
