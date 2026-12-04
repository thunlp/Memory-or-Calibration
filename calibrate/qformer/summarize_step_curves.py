#!/usr/bin/env python3
"""Combine per-series step curves into t6_step_curves.{json,csv,md} (CPU only).

    python calibrate/qformer/summarize_step_curves.py   # rewrites results/tables/t6_step_curves.*
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
CSV_COLUMNS = [
    "series", "step", "recent", "full_raw", "gold", "mismatch",
    *[f"{term}{suffix}" for term in ("delta_total", "delta_calib", "delta_content")
      for suffix in ("", "_iid_lo", "_iid_hi", "_cluster_lo", "_cluster_hi")],
    "share_calib", "memory_mean_pairwise_cosine",
]


def csv_lines(payload: dict) -> list[str]:
    lines = [",".join(CSV_COLUMNS)]
    for series, rows in payload.items():
        for row in rows:
            values = [series, str(row["step"])] + [
                repr(row["nll"][key]) for key in ("Recent", "FullRawWindow", "Gold", "Mismatch")]
            for term in ("delta_total", "delta_calib", "delta_content"):
                values += [repr(row[term]["iid"]["mean"]), *map(repr, row[term]["iid"]["ci95"]),
                           *map(repr, row[term]["cluster"]["ci95"])]
            values.append(repr(row["delta_calib"]["iid"]["mean"] / row["delta_total"]["iid"]["mean"]))
            values.append(repr(row["memory_mean_pairwise_cosine_i_neq_j"]))
            lines.append(",".join(values))
    return lines


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:+.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=ROOT / "results/per_sample/qformer_step_curves",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "results/tables/t6_step_curves.json",
    )
    args = parser.parse_args()
    payload = {}
    for path in sorted(args.root.glob("*/step_curve.json")):
        curve = json.loads(path.read_text())
        payload[path.parent.name] = sorted(curve, key=lambda row: int(row["step"]))
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    lines = [
        "# Q-Former step curves (existing checkpoints, pure inference)",
        "",
        "All intervals use the drift donor and 256 windows; `iid` and 18-trajectory cluster bootstrap intervals are in the JSON.",
        "",
    ]
    for series, rows in payload.items():
        lines += [
            f"## {series}",
            "",
            "| step | Gold | Mismatch | Δ_total | Δ_calib | Δ_content | share_calib | cos(M_i,M_j) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in rows:
            total = row["delta_total"]["iid"]["mean"]
            calib = row["delta_calib"]["iid"]["mean"]
            content = row["delta_content"]["iid"]["mean"]
            share = calib / total if abs(total) > 1e-9 else float("nan")
            lines.append(
                f"| {row['step']} | {row['nll']['Gold']:.3f} | "
                f"{row['nll']['Mismatch']:.3f} | {fmt(total)} | {fmt(calib)} | "
                f"{fmt(content)} | {share:.3f} | "
                f"{row['memory_mean_pairwise_cosine_i_neq_j']:.4f} |"
            )
        lines.append("")

    md = args.out.with_suffix(".md")
    md.write_text("\n".join(lines) + "\n")
    args.out.with_suffix(".csv").write_text("\n".join(csv_lines(payload)) + "\n")
    print(md)


if __name__ == "__main__":
    main()
