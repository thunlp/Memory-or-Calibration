#!/usr/bin/env python3
"""Schema and identity check over every per-sample NLL file.

Each row of an NLL file must carry a complete, finite Recent/Gold/Mismatch
triplet, and total = calib + content must hold for it.  Files without NLL arms
(action generations, redundancy diagnostics) are excluded by name, and the two
schemas with rows that legitimately lack a triplet must skip exactly the
expected number of rows.  Any other skipped row, a missing file or an
unexpected file fails the check.  Published means and CIs are compared
separately by tests/test_examples.py and tests/test_recompute.py.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Iterable, Mapping

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from calibrate.stats.summary import nll_triplet  # noqa: E402

PER = ROOT / "results/per_sample"
# No NLL arms by design.
EXCLUDED_DIRS = ("action_behavior/", "domain_spectrum/redundancy/")
# Rows without a triplet that are expected: Beacon windows without a donor.
EXPECTED_SKIPS = {
    "beacon/per_sample_1a_r128.jsonl": 9,
    "beacon/per_sample_1a_r512.jsonl": 10,
}
STEP_SERIES = ("original_qformer", "retrain_s42", "retrain_s43")
# Every per-sample NLL file, by path (74 per-sample files - 5 action - 6 redundancy).
EXPECTED_FILES = frozenset([
    "beacon/per_sample_1a_r128.jsonl",
    "beacon/per_sample_1a_r512.jsonl",
    "beacon/per_sample_s1_r512.jsonl",
    *(f"domain_spectrum/{m}/rows_{d}_h2048_r512.jsonl"
      for m in ("autocompressor", "icae") for d in ("calls", "gsm", "repo")),
    "gist_raw_reference/alpaca_plus.jsonl",
    "icae_native_template/native_template_per_sample.jsonl",
    "icae_native_template/native_template_raw_per_sample.jsonl",
    "public/autocompressor/per_sample.jsonl",
    "public/gist/per_sample.jsonl",
    "public/gist_alpaca/rows_alpaca_plus.jsonl",
    "public/icae_instruct/per_sample.jsonl",
    "public/icae_pretrained/per_sample.jsonl",
    "qformer/donor_drift/samples.jsonl",
    "qformer/retention/swe.jsonl",
    "qformer_step_curves/retrain_endpoints/s42/per_sample.jsonl",
    "qformer_step_curves/retrain_endpoints/s43/per_sample.jsonl",
    *(f"qformer_step_curves/{s}/step_{k:06d}/per_sample.jsonl"
      for s in STEP_SERIES for k in range(50, 501, 50)),
    *(f"raw_decomposition/{m}/{d}.jsonl" for m in ("autocompressor", "icae")
      for d in ("calls", "gsm", "prose", "repo", "repo_samerepo", "swe")),
])
assert len(EXPECTED_FILES) == 63


def rows(path: Path) -> Iterable[Mapping]:
    for line in path.read_text().splitlines():
        if line.strip():
            yield json.loads(line)


def main() -> None:
    worst = (0.0, None, None)
    checked = files = 0
    problems: list[str] = []
    seen: set[str] = set()
    for path in sorted(PER.rglob("*.jsonl")):
        rel = path.relative_to(PER).as_posix()
        if rel.startswith(EXCLUDED_DIRS):
            continue
        files += 1
        seen.add(rel)
        if rel not in EXPECTED_FILES:
            problems.append(f"{rel}: unexpected NLL file")
        skipped = 0
        for index, row in enumerate(rows(path), 1):
            try:
                recent, gold, mismatch = nll_triplet(row)
            except (KeyError, TypeError, ValueError):
                skipped += 1
                continue
            if not all(math.isfinite(v) for v in (recent, gold, mismatch)):
                problems.append(f"{rel}:{index} non-finite NLL")
                continue
            gap = abs((recent - gold) - (recent - mismatch) - (mismatch - gold))
            checked += 1
            if gap > worst[0]:
                worst = (gap, rel, index)
        if skipped != EXPECTED_SKIPS.get(rel, 0):
            problems.append(f"{rel}: skipped {skipped} rows, expected {EXPECTED_SKIPS.get(rel, 0)}")
    for rel in sorted(EXPECTED_FILES - seen):
        problems.append(f"{rel}: missing")
    print(json.dumps({"files": files, "rows_checked": checked,
                      "max_abs_identity_gap": worst[0],
                      "max_location": [worst[1], worst[2]],
                      "problems": problems}, indent=2))
    if problems or worst[0] > 1e-9 or checked == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
