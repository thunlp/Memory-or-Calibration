#!/usr/bin/env python3
"""Rebuild the Q-Former repeated-compression summary from its per-sample rows.

Reads results/per_sample/qformer/donor_drift/samples.jsonl and writes the
aggregate that qformer_drift_eval.py writes at the end of a run (stdlib only).

    python calibrate/qformer/summarize_drift.py [--out PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "calibrate/audit"))
from audit_metrics import summarize_drift_rows  # noqa: E402

ROWS = ROOT / "results/per_sample/qformer/donor_drift/samples.jsonl"
OUT = ROOT / "results/tables/supplements/qformer_drift/summary.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", type=Path, default=ROWS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    lines = args.rows.read_text(encoding="utf-8").splitlines()
    summary = summarize_drift_rows([json.loads(line) for line in lines if line.strip()])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")


if __name__ == "__main__":
    main()
