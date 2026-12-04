from __future__ import annotations

import unittest

import json
from pathlib import Path

from calibrate.audit.decomposition import choose_partner, decompose, identity_residual, org_key

ROOT = Path(__file__).resolve().parent.parent


class DecompositionTests(unittest.TestCase):
    def test_known_triplet(self) -> None:
        d = decompose(1.071, 0.616, 0.618)
        self.assertAlmostEqual(d["delta_total"], 0.455)
        self.assertAlmostEqual(d["delta_calib"], 0.453)
        self.assertAlmostEqual(d["delta_content"], 0.002)
        self.assertLessEqual(abs(identity_residual(1.071, 0.616, 0.618)), 1e-12)

    def test_choose_partner_ring_scan(self) -> None:
        groups = ["a", "a", "b", "c"]
        self.assertEqual(choose_partner(0, groups), 2)
        self.assertEqual(choose_partner(1, groups), 2)
        self.assertEqual(choose_partner(2, groups), 3)
        self.assertEqual(choose_partner(3, groups), 0)
        self.assertIsNone(choose_partner(0, ["a", "a"]))

    def test_strata_are_180_76(self) -> None:
        path = ROOT / "results/per_sample/qformer/donor_drift/samples.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        instance = {row["sample_id"]: row["instance_id"] for row in rows}
        same = 0
        for row in rows:
            donor = row["conditions"]["MismatchMemory"]["mismatch_partner_sample"]
            same += int(org_key(row["instance_id"]) == org_key(instance[donor]))
        self.assertEqual(len(rows) - same, 180)
        self.assertEqual(same, 76)


if __name__ == "__main__":
    unittest.main()
