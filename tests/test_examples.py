from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples/decompose_one_cell.py"


class ExampleTests(unittest.TestCase):
    def test_default_cell_matches_table(self) -> None:
        # The example exits non-zero unless the recomputed cell equals t1_swe.json.
        proc = subprocess.run([sys.executable, str(EXAMPLE)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("max |recomputed - published|: 0.0e+00", proc.stdout)

    def test_t1_cells_point_at_their_rows(self) -> None:
        # Every t1 cell's per_sample/selector must resolve to exactly n rows
        # (cheap check, no bootstrap), so the example works for any cell.
        sys.path.insert(0, str(EXAMPLE.parent))
        try:
            import decompose_one_cell as ex
        finally:
            sys.path.pop(0)
        cells = json.loads((ROOT / "results/tables/t1_swe.json").read_text())["cells"]
        self.assertEqual(len(cells), 15)
        self.assertEqual(len({(c["compressor"], ex.cell_key(c)) for c in cells}), 15)
        for cell in cells:
            with self.subTest(compressor=cell["compressor"], selector=cell["selector"]):
                self.assertTrue((ROOT / cell["per_sample"]).is_file(), cell["per_sample"])
                self.assertEqual(len(ex.select_rows(cell)), cell["n"])

    def test_every_t1_cell_recomputes_exactly(self) -> None:
        # Full 10k bootstrap for all 15 cells (about 10 s): means and CIs must
        # equal the published values, whether the cell was copied from an
        # audit summary (AutoCompressor, ICAE) or built from rows (Q-Former, Beacon).
        sys.path.insert(0, str(EXAMPLE.parent))
        try:
            import decompose_one_cell as ex
        finally:
            sys.path.pop(0)
        from calibrate.stats.summary import summarize_rows

        cells = json.loads((ROOT / "results/tables/t1_swe.json").read_text())["cells"]
        for cell in cells:
            with self.subTest(compressor=cell["compressor"], setting=ex.cell_key(cell)):
                ours = summarize_rows(ex.select_rows(cell))
                self.assertEqual(ours["n"], cell["n"])
                for term in ex.TERMS:
                    self.assertEqual(ours[term]["mean"], cell[term]["mean"])
                    self.assertEqual(tuple(ex.ci(ours[term])), tuple(ex.ci(cell[term])))

    def test_donor_strata_match_writeup(self) -> None:
        # Numbers quoted in the write-up and drawn in fig_donor_staircase (b).
        sys.path.insert(0, str(EXAMPLE.parent))
        try:
            import donor_strata
        finally:
            sys.path.pop(0)
        with contextlib.redirect_stdout(io.StringIO()):
            out = donor_strata.main()
        qf = out["qformer"]["32k_r1k"]
        self.assertEqual((qf["cross"]["n"], qf["same"]["n"]), (180, 76))
        self.assertEqual(round(qf["cross"]["calib_share"], 3), 0.995)
        self.assertEqual(round(qf["same"]["calib_share"], 3), 0.998)
        ac = out["autocompressor"]["1a_r128"]
        self.assertEqual(round(ac["cross"]["calib_share"], 3), 0.563)
        self.assertEqual(round(ac["same"]["calib_share"], 3), 0.871)
        self.assertEqual(round(out["icae_instruct"]["1a_r128"]["same"]["delta_calib"], 3), 0.193)
        cross = [cell["cross"]["n"] for name in donor_strata.PUBLIC for cell in out[name].values()]
        self.assertEqual((min(cross), max(cross)), (107, 129))


if __name__ == "__main__":
    unittest.main()
