#!/usr/bin/env python3
"""Rebuild summary_*.json from per_sample_*.jsonl (robust metrics, no GPU).

Used after an audit run so a summary-side fix (e.g. dropping the unstable
per-sample recovery ratio) does not require re-scoring 650 windows.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_public_beacon import read_jsonl, summarise  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--ratios", default="8,16")
    args = parser.parse_args()
    ratios = [int(item) for item in args.ratios.split(",") if item]
    combined = {}
    for row_path in sorted(args.audit_dir.glob("per_sample_*.jsonl")):
        setting = row_path.stem.replace("per_sample_", "")
        rows = read_jsonl(row_path)
        per_ratio = {}
        for ratio in ratios:
            subset = [
                dict(
                    row,
                    nll={
                        **row["nll"],
                        "Gold": row["nll"].get(f"Gold@{ratio}"),
                        "Mismatch": row["nll"].get(f"Mismatch@{ratio}"),
                    },
                )
                for row in rows
            ]
            per_ratio[str(ratio)] = summarise(subset)
        block = {
            "n": len(rows),
            "per_ratio": per_ratio,
            "recent_gap": max(abs(float(r["gaps"]["Recent_vs_RawRecent"])) for r in rows),
            "full_gap": max(abs(float(r["gaps"]["Full_vs_RawGold"])) for r in rows),
        }
        combined[setting] = block
        (args.audit_dir / f"summary_{setting}.json").write_text(
            json.dumps(block, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps({"event": "summary", "setting": setting, "n": len(rows),
                          "recent_gap": block["recent_gap"], "full_gap": block["full_gap"]}))
    (args.audit_dir / "summary.json").write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
