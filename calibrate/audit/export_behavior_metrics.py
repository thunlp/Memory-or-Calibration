#!/usr/bin/env python3
"""Export all five behavior metrics with sample-level and cluster-level CIs.

Inputs (existing jsonl products only, no model runs), read from --in-dir
(default results/per_sample/action_behavior/):
  Beacon r512                 beacon_1a_r512.jsonl
  Beacon r128                 beacon_1a_r128.jsonl
  AutoCompressor r512 (n=60)  autocompressor_1a_r512.jsonl
All three are required; the script exits non-zero if one is missing.

    python calibrate/audit/export_behavior_metrics.py          # rewrites results/tables/t4_action.json

For each source: arm means for tool_name_exact / tool_call_validity /
argument_key_f1 / token_f1 / exact_match, plus paired Gold-Recent and
Gold-Mismatch bootstrap CIs (iid, 10k, seed 42) and trajectory-cluster CIs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

METRICS = ("tool_name_exact", "tool_call_validity", "argument_key_f1", "token_f1", "exact_match")
ARMS = ("Recent", "Gold", "Mismatch")


def boot(values, n_boot=10000, seed=42):
    # math.fsum: exact sums, so the output is the same on every Python version
    # (sum() switched to compensated float summation in 3.12).
    if not values:
        return {"n": 0, "mean": None, "ci95": None}
    rng = random.Random(seed)
    n = len(values)
    means = sorted(math.fsum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {"n": n, "mean": math.fsum(values) / n,
            "ci95": [means[int(0.025 * (n_boot - 1))], means[int(0.975 * (n_boot - 1))]]}


def cluster(values_by_traj, n_boot=10000, seed=42):
    trajs = sorted(values_by_traj)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        picked = [trajs[rng.randrange(len(trajs))] for _ in trajs]
        selected = [v for t in picked for v in values_by_traj[t]]
        means.append(math.fsum(selected) / len(selected))
    means.sort()
    flat = [v for t in trajs for v in values_by_traj[t]]
    return {"n": len(flat), "n_traj": len(trajs), "mean": math.fsum(flat) / len(flat),
            "ci95": [means[int(0.025 * (n_boot - 1))], means[int(0.975 * (n_boot - 1))]]}


def load_rows(path: Path, arm_map: dict[str, str], traj_key: str, behavior_key: str = "behavior"):
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        behavior = row.get(behavior_key) or {}
        if not all(arm in behavior for arm in arm_map):
            continue
        rows.append(
            {
                "sample_id": str(row.get("sample_id")),
                "traj": str(row.get(traj_key) or row.get("group_id") or row.get("sample_id")),
                "behavior": {clean: behavior[raw] for raw, clean in arm_map.items()},
            }
        )
    return rows


def summarize(rows):
    out = {"n": len(rows), "n_traj": len({r["traj"] for r in rows}), "arms": {}, "paired": {}}
    for arm in ARMS:
        out["arms"][arm] = {}
        for metric in METRICS:
            values = [float(r["behavior"][arm][metric]) for r in rows
                      if r["behavior"][arm].get(metric) is not None]
            out["arms"][arm][metric] = boot(values)
    for left, right in (("Gold", "Recent"), ("Gold", "Mismatch")):
        for metric in METRICS:
            diffs, by_traj = [], {}
            for row in rows:
                a = row["behavior"][left].get(metric)
                b = row["behavior"][right].get(metric)
                if a is None or b is None:
                    continue
                d = float(a) - float(b)
                diffs.append(d)
                by_traj.setdefault(row["traj"], []).append(d)
            out["paired"][f"{left}_minus_{right}:{metric}"] = {"iid": boot(diffs), "cluster": cluster(by_traj)}
    return out


ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "Beacon r512": "beacon_1a_r512.jsonl",
    "Beacon r128": "beacon_1a_r128.jsonl",
    "AutoCompressor r512 (n=60)": "autocompressor_1a_r512.jsonl",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", type=Path, default=ROOT / "results/per_sample/action_behavior")
    parser.add_argument("--out", type=Path, default=ROOT / "results/tables/t4_action.json")
    parser.add_argument("--markdown", type=Path, default=None, help="optional Markdown summary path")
    args = parser.parse_args()
    missing = [name for name in SOURCES.values() if not (args.in_dir / name).is_file()]
    if missing:
        raise SystemExit(f"missing inputs in {args.in_dir}: {', '.join(missing)}")
    arm_map = {"Recent": "Recent", "Gold": "Gold", "Mismatch": "Mismatch"}
    sources = {name: summarize(load_rows(args.in_dir / filename, arm_map, "group_id"))
               for name, filename in SOURCES.items()}
    args.out.write_text(json.dumps(sources, indent=2, sort_keys=True) + "\n")
    if args.markdown is not None:
        args.markdown.write_text(markdown(sources))
    print(json.dumps({k: {"n": v["n"], "n_traj": v["n_traj"]} for k, v in sources.items()}, indent=2))


def markdown(sources: dict) -> str:
    lines = ["# All five action-level metrics (95% CI)", "",
             "Sources: Beacon `r512/r128`; AutoCompressor `n=60` (exploratory subset).", "",
             "`iid` = window-level paired bootstrap; `cluster` = trajectory-level cluster bootstrap (10k, seed 42). "
             "All arm means and differences use the same set of scorable samples.", "",
             "No action-level primary metric was pre-specified; the write-up uses `tool_name_exact` "
             "as its narrative metric, which is a presentation choice, not a pre-registration.", ""]
    for name, block in sources.items():
        lines += [f"## {name} (n={block['n']}, trajectories={block['n_traj']})", "",
                  "| Arm | " + " | ".join(METRICS) + " |",
                  "|---|" + "---:|" * len(METRICS)]
        for arm in ARMS:
            cells = [f"{block['arms'][arm][m]['mean']:.3f}" for m in METRICS]
            lines.append(f"| {arm} | " + " | ".join(cells) + " |")
        lines += ["", "| Pair | Metric | mean | iid 95% CI | cluster 95% CI |", "|---|---|---:|---|---|"]
        for key, value in block["paired"].items():
            i, c = value["iid"], value["cluster"]
            lines.append(f"| {key.split(':')[0].replace('_minus_', ' − ')} | {key.split(':')[1]} | "
                         f"{i['mean']:+.3f} | [{i['ci95'][0]:+.3f}, {i['ci95'][1]:+.3f}] | "
                         f"[{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] |")
        lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
