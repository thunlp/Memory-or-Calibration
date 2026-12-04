#!/usr/bin/env python3
"""Summaries of the ICAE instruction-tuned native-template audit (stdlib only).

Rebuilds the three JSON files in ``results/per_sample/icae_native_template/``
from the per-sample rows written by ``audit_icae_instruct.py``:

  native_template_summary.json      compressor decomposition
  native_template_raw_summary.json  the same plus the raw-text reference
  raw_reference_bootstrap.json      shares, retention and beta

Every interval comes from one joint paired resample (10,000 draws, seed 42)
shared by all quantities, with percentile indices int(q*(B-1)); the draws are
the same as those of ``calibrate.stats.bootstrap.paired_bootstrap_ci``.
Point estimates are full-sample values.

    python calibrate/audit/native_template_summary.py [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results/per_sample/icae_native_template"
N_BOOT = 10_000
SEED = 42

DELTA_COLUMNS = {
    "delta_total": ("Recent", "Gold"),
    "delta_calib": ("Recent", "Mismatch"),
    "delta_content": ("Mismatch", "Gold"),
    "raw_delta_total": ("RawRecent", "RawGold"),
    "raw_delta_calib": ("RawRecent", "RawMismatch"),
    "raw_delta_content": ("RawMismatch", "RawGold"),
}


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _ratios(d: Mapping[str, float]) -> dict[str, float]:
    share = d["delta_calib"] / d["delta_total"]
    raw_share = d["raw_delta_calib"] / d["raw_delta_total"]
    rho_content = d["delta_content"] / d["raw_delta_content"]
    rho_calib = d["delta_calib"] / d["raw_delta_calib"]
    return {
        "share_calib": share,
        "raw_share_calib": raw_share,
        "delta_share_pp": (share - raw_share) * 100.0,
        "rho_content": rho_content,
        "rho_calib": rho_calib,
        "beta": rho_calib - rho_content,
    }


def _percentiles(draws: list[float]) -> list[float]:
    draws = sorted(draws)
    return [draws[int(0.025 * (len(draws) - 1))], draws[int(0.975 * (len(draws) - 1))]]


def bootstrap(rows: Sequence[Mapping], with_raw: bool) -> dict[str, dict]:
    """Full-sample means and joint paired-bootstrap CIs of every statistic."""
    names = [k for k in DELTA_COLUMNS if with_raw or not k.startswith("raw_")]
    columns = {}
    for name in names:
        left, right = DELTA_COLUMNS[name]
        arm = "raw_nll" if name.startswith("raw_") else "nll"
        columns[name] = [float(r[arm][left]) - float(r[arm][right]) for r in rows]
    n = len(rows)
    point = {k: sum(v) / n for k, v in columns.items()}
    if with_raw:
        point.update(_ratios(point))
    draws: dict[str, list[float]] = {k: [] for k in point}
    rng = random.Random(SEED)
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        means = {k: sum(v[i] for i in idx) / n for k, v in columns.items()}
        if with_raw:
            means.update(_ratios(means))
        for k, v in means.items():
            draws[k].append(v)
    return {k: {"mean": point[k], "ci95": _percentiles(draws[k])} for k in point}


def _arm_means(rows: Sequence[Mapping], arm: str) -> dict[str, float]:
    keys = sorted(rows[0][arm])
    return {k: sum(float(r[arm][k]) for r in rows) / len(rows) for k in keys}


def summaries(rows: Sequence[Mapping], raw_rows: Sequence[Mapping] | None) -> dict[str, dict]:
    """Return {file name: payload} for the summaries that the rows support."""
    def decomposition(stats: Mapping[str, dict], prefix: str = "") -> dict:
        out = {}
        for term in ("delta_total", "delta_calib", "delta_content"):
            s = stats[prefix + term]
            lo, hi = s["ci95"]
            out[prefix + term] = {"ci95": [lo, hi], "excludes_zero": bool(lo > 0 or hi < 0),
                                  "mean": s["mean"]}
        return out

    setting = rows[0]["setting"]
    stats = bootstrap(rows, with_raw=False)
    files = {"native_template_summary.json": {
        "n": len(rows), "setting": setting, "nll": _arm_means(rows, "nll"),
        **decomposition(stats)}}
    if raw_rows is not None:
        joint = bootstrap(raw_rows, with_raw=True)
        files["native_template_raw_summary.json"] = {
            "n": len(raw_rows), "setting": raw_rows[0]["setting"],
            "nll": _arm_means(raw_rows, "nll"), "raw_nll": _arm_means(raw_rows, "raw_nll"),
            **decomposition(joint), **decomposition(joint, "raw_"),
            "rho_content": joint["rho_content"], "rho_calib": joint["rho_calib"]}
        files["raw_reference_bootstrap.json"] = joint
    return files


def write(files: Mapping[str, dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        (out_dir / name).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--in-dir", type=Path, default=DATA)
    parser.add_argument("--out-dir", type=Path, default=DATA)
    args = parser.parse_args()
    rows = load(args.in_dir / "native_template_per_sample.jsonl")
    raw_rows = load(args.in_dir / "native_template_raw_per_sample.jsonl")
    write(summaries(rows, raw_rows), args.out_dir)


if __name__ == "__main__":
    main()
