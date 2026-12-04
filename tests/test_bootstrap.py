from __future__ import annotations

import unittest

from calibrate.stats.bootstrap import cluster_bootstrap_ci, paired_bootstrap_ci, ratio_bootstrap_ci


class BootstrapTests(unittest.TestCase):
    def test_paired_deterministic(self) -> None:
        values = [0.1, 0.2, 0.3, 0.4, 0.5]
        a = paired_bootstrap_ci(values)
        b = paired_bootstrap_ci(values)
        self.assertEqual(a, b)
        self.assertLessEqual(a["ci95"][0], a["mean"])
        self.assertGreaterEqual(a["ci95"][1], a["mean"])

    def test_ratio_bootstrap(self) -> None:
        num = [0.2, 0.3, 0.4, 0.5]
        den = [0.5, 0.6, 0.7, 0.8]
        result = ratio_bootstrap_ci(num, den)
        self.assertAlmostEqual(result["mean"], 0.5384615384615384)
        self.assertLessEqual(result["ci95"][0], result["mean"])
        self.assertGreaterEqual(result["ci95"][1], result["mean"])

    def test_ratio_bootstrap_shares_indices(self) -> None:
        # Numerator and denominator are resampled with the same indices, so a
        # ratio of a series to itself is exactly 1 in every resample.
        values = [0.3, -0.1, 0.7, 0.2, 0.9, -0.4, 0.5]
        result = ratio_bootstrap_ci(values, values)
        self.assertEqual(result["mean"], 1.0)
        self.assertEqual(list(result["ci95"]), [1.0, 1.0])
        doubled = ratio_bootstrap_ci([2 * v for v in values], values)
        self.assertAlmostEqual(doubled["ci95"][0], 2.0)
        self.assertAlmostEqual(doubled["ci95"][1], 2.0)

    def test_cluster_bootstrap(self) -> None:
        values = {"t1": [1.0, 1.2], "t2": [2.0, 2.2], "t3": [3.0]}
        result = cluster_bootstrap_ci(values)
        self.assertEqual(result["n"], 5)
        self.assertEqual(result["n_clusters"], 3)
        self.assertLessEqual(result["ci95"][0], result["mean"])
        self.assertGreaterEqual(result["ci95"][1], result["mean"])

    def test_beacon_ratio_differences_with_zero_full_sample_denominator(self) -> None:
        # Some resamples have a non-zero denominator but the full sample does not:
        # the point estimate is undefined and the report says "not reported".
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibrate/compressors/beacon"))
        try:
            import retention_table as rt
        finally:
            sys.path.pop(0)
        beta = rt.boot_beta([1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [1.0, 1.0], n_boot=50)
        share = rt.boot_share_diff([1.0, 1.0], [1.0, -1.0], [1.0, 1.0], [1.0, 1.0], n_boot=50)
        self.assertIsNone(beta["mean"])
        self.assertIsNone(share["mean"])
        positive = {"above_zero": True, "mean": 1.0}
        self.assertTrue(rt.beta_report(beta, positive, positive).startswith("not reported"))
        self.assertTrue(rt.share_diff_report(share, positive, positive, positive, positive)
                        .startswith("not reported"))


if __name__ == "__main__":
    unittest.main()
