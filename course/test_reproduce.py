"""Synthetic-only checks: python -B -m unittest discover -s course -p test_reproduce.py."""

import io
import unittest
from unittest.mock import patch

import numpy as np

from reproduce import benchmark, compare, folds, matrices, synthetic_data, ward, ward_designs, ward_probe_scores


class ReproduceTest(unittest.TestCase):
    def test_synthetic_cache_and_determinism(self):
        d = synthetic_data()
        with io.BytesIO() as buffer:
            np.savez(buffer, **d)
            buffer.seek(0)
            with np.load(buffer, allow_pickle=False) as cache:
                result = benchmark(cache, draws=16)
                ward_result = ward(cache, draws=16)
        self.assertEqual(result, benchmark(d, draws=16))
        self.assertEqual(set(result), {"edema", "effusion"})
        for finding, stats in result.items():
            mask = (d["split"] == "test") & np.isin(d[finding], (0, 1))
            self.assertEqual(stats["test"]["rows"], mask.sum())
            self.assertEqual(len(stats["test"]["metrics"]), 5)
        self.assertEqual(ward_result, ward(d, draws=16))
        self.assertEqual(ward_result["test"]["rows"], (d["split"] == "test").sum())

    def test_outer_held_out_report_flags_never_used(self):
        d = synthetic_data()
        train = np.flatnonzero(d["split"] == "train")
        fit, score = next(folds(train, d["outcome"], d["patient"]))
        self.assertFalse(np.intersect1d(d["patient"][fit], d["patient"][score]).size)
        before = ward_designs(d, fit, score)
        d["edema"][score] = np.nan
        d["effusion"][score] = np.nan
        for arm, (a, b) in ward_designs(d, fit, score).items():
            np.testing.assert_array_equal(a, before[arm][0])
            np.testing.assert_array_equal(b, before[arm][1])
        base = before["labs_plus_view"][0]
        aug = before["labs_plus_view_plus_two_nih_scores"][0]
        self.assertEqual(aug.shape[1], base.shape[1] + 2)

    def test_nested_probe_scoring_is_patient_disjoint_and_covers_each_row(self):
        d = synthetic_data()
        train = np.flatnonzero(d["split"] == "train")
        outer = list(folds(train, d["outcome"], d["patient"]))
        outer.append((train, np.flatnonzero(d["split"] != "train")))
        with patch("reproduce.ward_probe_scores", wraps=ward_probe_scores) as probe:
            ward(d, draws=4)
        calls = [call.args[1:] for call in probe.call_args_list]
        self.assertEqual(len(calls), 6 * len(outer))
        for i, (fit, score) in enumerate(outer):
            *inner, (probe_fit, probe_score) = calls[6*i:6*(i+1)]
            np.testing.assert_array_equal(probe_fit, fit)
            np.testing.assert_array_equal(np.sort(probe_score), np.sort(score))
            np.testing.assert_array_equal(np.sort(np.concatenate([b for _, b in inner])), fit)
            for a, b in inner:
                np.testing.assert_array_equal(np.sort(np.r_[a, b]), fit)
                self.assertFalse(np.intersect1d(d["patient"][a], d["patient"][b]).size)

    def test_inner_probe_cross_fit_needs_report_classes_not_risk_classes(self):
        d = synthetic_data()
        fit = np.flatnonzero(d["split"] == "train")
        score = np.flatnonzero(d["split"] == "test")
        d["outcome"][fit] = 0
        a, b = ward_designs(d, fit, score)["labs_plus_view_plus_two_nih_scores"]
        self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())

    def test_labs_use_fitting_statistics_only(self):
        x = np.array([[0], [1], [1]])
        labs = np.array([[2, np.nan], [4, np.nan], [np.nan, 99]])
        a, b = matrices(x, np.array([0, 1]), np.array([2]), labs=labs)
        np.testing.assert_array_equal(a, [[-1, -1, 0, 1], [1, 1, 0, 1]])
        np.testing.assert_array_equal(b, [[1, 0, 1, 0]])

    def test_patient_bootstrap_is_paired_and_clustered(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([.2, .3, .1, .4])
        out = compare(y, np.array([11, 11, 22, 22]), {"base": p, "same": p}, "base", 64)
        self.assertEqual(out["valid_draws"], 64)  # every whole patient has both classes
        for result in out["difference_vs_baseline"]["same"].values():
            self.assertEqual(result, {"delta": 0, "ci95_percentile": [0, 0]})

    def test_reject_patient_overlap(self):
        d = synthetic_data()
        d["patient"][-1] = d["patient"][0]
        with self.assertRaisesRegex(ValueError, "patient occurs"):
            benchmark(d, draws=1)


if __name__ == "__main__":
    unittest.main()
