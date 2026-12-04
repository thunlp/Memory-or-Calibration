from __future__ import annotations

import json
import unittest
from pathlib import Path

from calibrate.stats.summary import nll_triplet, summarize_rows

ROOT = Path(__file__).resolve().parent.parent
PER = ROOT / "results/per_sample"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def assert_cell(test: unittest.TestCase, block: dict, total: float, calib: float, content: float):
    test.assertAlmostEqual(block["delta_total"]["mean"], total, delta=0.001)
    test.assertAlmostEqual(block["delta_calib"]["mean"], calib, delta=0.001)
    test.assertAlmostEqual(block["delta_content"]["mean"], content, delta=0.001)


class RecomputeTests(unittest.TestCase):
    def test_autocompressor_2k128(self) -> None:
        rows = load_jsonl(PER / "public/autocompressor/per_sample.jsonl")
        rows = [r for r in rows if r.get("task") == "swe" and r.get("setting") == "1a_r128"]
        assert_cell(self, summarize_rows(rows), 0.767, 0.535, 0.232)

    def test_icae_pretrained_2k512(self) -> None:
        rows = load_jsonl(PER / "public/icae_pretrained/per_sample.jsonl")
        rows = [r for r in rows if r.get("task") == "swe" and r.get("setting") == "1a_r512"]
        assert_cell(self, summarize_rows(rows), 0.559, 0.480, 0.078)

    def test_qformer(self) -> None:
        rows = load_jsonl(PER / "qformer/donor_drift/samples.jsonl")
        assert_cell(self, summarize_rows(rows), 0.455, 0.453, 0.002)

    def test_beacon_2k512(self) -> None:
        rows = load_jsonl(PER / "beacon/per_sample_1a_r512.jsonl")
        rows = [r for r in rows if "Gold@8" in r.get("nll", {}) and "Mismatch@8" in r.get("nll", {})]
        assert_cell(self, summarize_rows(rows), 0.849, 0.469, 0.380)

    def test_identity_all_core_rows(self) -> None:
        files = [
            PER / "public/autocompressor/per_sample.jsonl",
            PER / "public/icae_pretrained/per_sample.jsonl",
            PER / "public/icae_instruct/per_sample.jsonl",
            PER / "public/gist/per_sample.jsonl",
            PER / "qformer/donor_drift/samples.jsonl",
        ]
        worst = 0.0
        for path in files:
            for row in load_jsonl(path):
                try:
                    recent, gold, mismatch = nll_triplet(row)
                except (KeyError, TypeError, ValueError):
                    continue
                total = recent - gold
                calib = recent - mismatch
                content = mismatch - gold
                worst = max(worst, abs(total - calib - content))
        self.assertLessEqual(worst, 1e-9)

    def test_icae_native_template_uses_canonical_bootstrap(self) -> None:
        # The native-template summary must use the shared bootstrap (indices
        # int(q*(B-1)), seed 42) and full-sample point estimates.
        from calibrate.stats.bootstrap import paired_bootstrap_ci

        data = PER / "icae_native_template"
        rows = load_jsonl(data / "native_template_per_sample.jsonl")
        published = json.loads((data / "native_template_summary.json").read_text())
        for term, (left, right) in {"delta_total": ("Recent", "Gold"),
                                    "delta_calib": ("Recent", "Mismatch"),
                                    "delta_content": ("Mismatch", "Gold")}.items():
            ours = paired_bootstrap_ci(r["nll"][left] - r["nll"][right] for r in rows)
            self.assertEqual(published[term]["mean"], ours["mean"])
            self.assertEqual(published[term]["ci95"], ours["ci95"])


if __name__ == "__main__":
    unittest.main()
