from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PER = ROOT / "results/per_sample/action_behavior"

# t4_action.json block -> released per-sample file.  The full table, including
# the bootstrap CIs, is rebuilt by calibrate/audit/export_behavior_metrics.py
# (about 15 s); this test only checks n, trajectories and the arm means.
SOURCES = {
    "Beacon r512": "beacon_1a_r512.jsonl",
    "Beacon r128": "beacon_1a_r128.jsonl",
    "AutoCompressor r512 (n=60)": "autocompressor_1a_r512.jsonl",
}
ARMS = ("Recent", "Gold", "Mismatch")
METRICS = ("tool_name_exact", "tool_call_validity", "argument_key_f1", "token_f1", "exact_match")


class ActionTableTests(unittest.TestCase):
    def test_every_t4_block_has_its_rows(self) -> None:
        table = json.loads((ROOT / "results/tables/t4_action.json").read_text())
        self.assertEqual(set(table), set(SOURCES))
        for name, filename in SOURCES.items():
            with self.subTest(source=name):
                rows = [json.loads(line) for line in (PER / filename).read_text().splitlines() if line.strip()]
                rows = [r for r in rows if all(arm in (r.get("behavior") or {}) for arm in ARMS)]
                block = table[name]
                self.assertEqual(len(rows), block["n"])
                self.assertEqual(len({str(r.get("group_id") or r["sample_id"]) for r in rows}), block["n_traj"])
                for arm in ARMS:
                    for metric in METRICS:
                        values = [float(r["behavior"][arm][metric]) for r in rows
                                  if r["behavior"][arm].get(metric) is not None]
                        self.assertAlmostEqual(sum(values) / len(values), block["arms"][arm][metric]["mean"], places=12)


if __name__ == "__main__":
    unittest.main()
