"""Synthetic-only checks for reproduce_extensions.py.

Run from repository root:
  python3 -B -m unittest discover -s course -p 'test_reproduce_extensions.py'
  PYTHONPATH=course python3 -B -m unittest discover -s course -p 'test_reproduce_extensions.py'
"""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

try:
    from course import reproduce, reproduce_extensions as ext
except ImportError:  # unittest discover -s course puts course/ on sys.path
    import reproduce
    import reproduce_extensions as ext


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStatisticsAndBootstraps(unittest.TestCase):
    def test_holm_and_bh_known_values(self):
        self.assertEqual(ext.holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertEqual(ext.holm_adjust([0.01, 0.02, 0.03, 0.04, 0.05]),
                         [0.05, 0.08, 0.09, 0.09, 0.09])
        for got, want in zip(ext.holm_adjust([0.2, 0.2, 0.2]), [0.6, 0.6, 0.6]):
            self.assertAlmostEqual(got, want, places=12)
        self.assertEqual(ext.holm_adjust([0.8, 0.9]), [1.0, 1.0])  # sorted 0.8*2=1.6->1.0, running max keeps 1.0
        for p in ([0.001, 0.012, 0.04, 0.4], [0.5]):
            q = ext.bh_adjust(p)
            self.assertTrue(all(0.0 <= v <= 1.0 for v in q))
            self.assertTrue(all(bv >= av - 1e-15 for av, bv in zip(p, q)))  # BH q >= raw p
        with self.assertRaises(ValueError):
            ext.holm_adjust([0.2, 1.5])

    def test_matrix_bootstrap_matches_reproduce_compare(self):
        d = reproduce.synthetic_data()
        y_full = d["edema"]
        test = np.flatnonzero((d["split"] == "test") & np.isin(y_full, (0, 1)))
        y = y_full[test]
        patient = d["patient"][test]
        rng = np.random.default_rng(7)
        p0 = rng.uniform(size=len(y))
        p1 = np.clip(p0 + rng.normal(0, 0.15, size=len(y)), 0, 1)
        preds = {"view_only": p0, "arm_a": p1}
        base = reproduce.compare(y, patient, preds, "view_only", 64)
        point, samples, meta = ext._paired_matrix_bootstrap(y, patient, preds, 64, seed=ext.SEED)
        self.assertEqual(meta["valid_draws"], 64)
        s0 = ext._contrast_from_arrays(point["arm_a"]["ap"], point["view_only"]["ap"],
                                       samples["ap"][:, 1] - samples["ap"][:, 0])
        b0 = base["difference_vs_baseline"]["arm_a"]["ap"]
        self.assertAlmostEqual(s0["delta"], b0["delta"], places=12)
        self.assertAlmostEqual(s0["ci95_percentile_unadjusted"][0], b0["ci95_percentile"][0], places=12)
        self.assertAlmostEqual(s0["ci95_percentile_unadjusted"][1], b0["ci95_percentile"][1], places=12)
        # Identical predictions give zero delta, zero-width CI and p = 1.
        diff0 = samples["ap"][:, 0] - samples["ap"][:, 0]
        same = ext._contrast_from_arrays(point["view_only"]["ap"], point["view_only"]["ap"], diff0)
        self.assertEqual(same["delta"], 0.0)
        self.assertEqual(same["ci95_percentile_unadjusted"], [0.0, 0.0])
        self.assertEqual(same["p_boot_two_sided"], 1.0)

    def test_grouped_folds_drawer_principle_and_fallback(self):
        # Only 2 distinct positive patients: neither 5-fold nor 3-fold can give
        # every held-out fold a positive class. Must raise ValueError cleanly,
        # never loop over new seeds.
        rows = np.arange(40)
        patient = np.repeat(np.arange(10), 4)
        y = np.zeros(40, dtype=int)
        y[0:8] = 1  # patients 0 and 1 only
        with self.assertRaises(ValueError):
            ext.grouped_folds(y, rows, patient, preferred=5, min_splits=3, seed=42)

        # 20 positive patients and 20 negative patients -> 5-fold passes first try.
        y2 = np.zeros(40, dtype=int)
        y2[:20] = 1
        folds, k_used = ext.grouped_folds(y2, rows, patient, preferred=5, min_splits=3, seed=42)
        self.assertEqual(k_used, 5)
        self.assertEqual(len(folds), 5)
        for a, b in folds:
            self.assertEqual(np.unique(y2[a]).size, 2)
            self.assertEqual(np.unique(y2[b]).size, 2)
            self.assertEqual(np.intersect1d(patient[a], patient[b]).size, 0)

    def test_aggregate_guard_and_ks(self):
        for bad in ({"patient": [1, 2]}, {"hadm_id": 1}, {"x": float("nan")},
                    {"x": list(range(65))}):
            with self.assertRaises(ValueError):
                ext._assert_aggregate(bad)
        ext._assert_aggregate({"n_patients": 12, "ci": [0.1, 0.2], "nested": [{"ap": 0.8}]})
        self.assertAlmostEqual(ext._ks_stat(np.array([0.1, 0.2]), np.array([0.8, 0.9])), 1.0)
        self.assertAlmostEqual(ext._ks_stat(np.array([0.1, 0.2]), np.array([0.1, 0.2])), 0.0)


class TestLabelAudit(unittest.TestCase):
    def test_four_state_counts_and_joint_matrix(self):
        d = reproduce.synthetic_data()
        out = ext.label_audit(d)
        for label in ("edema", "effusion"):
            entry = out["labels"][label]
            for s in ext.SPLITS:
                block = entry["by_split"][s]
                s_rows = d["split"] == s
                y = d[label][s_rows]
                self.assertEqual(block["n_total"], int(s_rows.sum()))
                self.assertEqual(
                    block["n_pos_1"] + block["n_neg_0"] + block["n_uncertain_minus1"] + block["n_blank_nan"],
                    block["n_total"],
                )
                explicit = int(np.sum(np.isin(y, (0, 1))))
                self.assertEqual(block["n_explicit"], explicit)
                self.assertAlmostEqual(block["explicit_retention"], explicit / int(s_rows.sum()), places=12)
                lo, hi = block["explicit_retention_wilson95"]
                self.assertLessEqual(lo, block["explicit_retention"])
                self.assertGreaterEqual(hi, block["explicit_retention"])
                j = entry["joint_state_cells_with_other_finding"][s]
                self.assertEqual(j["sum_of_16_cells"], j["n_split_rows"])
        # Known canonical on-file test explicit counts are not in synthetic data, but
        # synthetic test explicit prevalence is internally consistent.
        test_b = out["labels"]["edema"]["by_split"]["test"]
        self.assertAlmostEqual(test_b["explicit_prevalence"], test_b["n_pos_1"] / test_b["n_explicit"], places=12)


class TestEncoderPairwise(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = reproduce.synthetic_data()
        cls.out = ext.encoder_pairwise(cls.d, draws=32)

    def test_protocol_matches_reproduce_benchmark_exactly(self):
        base = reproduce.benchmark(self.d, draws=32)
        for label in ("edema", "effusion"):
            lb = self.out["per_label"][label]
            self.assertEqual(lb["selected_C"], base[label]["selected_C"])
            for arm in ("view_only", "view_plus_nih", "view_plus_imagenet", "view_plus_deit", "view_plus_vim"):
                for m in ("ap", "auroc"):
                    self.assertAlmostEqual(lb["test"]["metrics"][arm][m], base[label]["test"]["metrics"][arm][m], places=12)
            # Contrast view_only minus view_plus_arm is the negation of benchmark delta and swapped CI.
            c = lb["test"]["contrasts"]["view_only__minus__view_plus_nih"]["ap"]
            b = base[label]["test"]["paired_patient_bootstrap"]["difference_vs_baseline"]["view_plus_nih"]["ap"]
            self.assertAlmostEqual(c["delta"], -b["delta"], places=12)
            self.assertAlmostEqual(c["ci95_percentile_unadjusted"][0], -b["ci95_percentile"][1], places=12)
            self.assertAlmostEqual(c["ci95_percentile_unadjusted"][1], -b["ci95_percentile"][0], places=12)
            # All 6 encoder pairs exist and have exploratory BH q; Holm family size = 4.
            enc_pairs = []
            for k1 in ext.ENCODERS:
                for k2 in ext.ENCODERS:
                    if k1 < k2:
                        enc_pairs.append((f"view_plus_{k1}", f"view_plus_{k2}"))
            self.assertEqual(len(enc_pairs), 6)
            for a, b in enc_pairs:
                keys = (f"{a}__minus__{b}", f"{b}__minus__{a}")
                entry = next(lb["test"]["contrasts"][k] for k in keys if k in lb["test"]["contrasts"])
                self.assertIsNotNone(entry["exploratory_six_encoder_pairs_bh_q_ap"])
            holm_entries = [v for v in lb["test"]["contrasts"].values()
                            if v["in_pre_specified_primary_family"]]
            self.assertEqual(len(holm_entries), 2)
            for entry in holm_entries:
                hp = entry["multiplicity"]["pre_specified_family_holm_p_ap"]
                self.assertEqual(entry["multiplicity"]["family_size"], 4)
                self.assertGreaterEqual(hp, entry["ap"]["p_boot_two_sided"] - 1e-15)

    def test_determinism_and_json_serializable(self):
        again = ext.encoder_pairwise(self.d, draws=32)
        self.assertEqual(self.out, again)
        env = ext._envelope("encoder_pairwise", self.out, result_origin="synthetic_smoke",
                            input_info={"cache_name": "synthetic_data()", "archive_sha256": None})
        json.dumps(env, allow_nan=False)


class TestViewStrata(unittest.TestCase):
    def test_subgroup_counts_and_constant_view_note(self):
        d = reproduce.synthetic_data()
        out = ext.view_strata(d, draws=24)
        for label in ("edema", "effusion"):
            lb = out["per_label"][label]
            for v_key, v_val in (("PA_0", 0), ("AP_1", 1)):
                mask = (d["split"] == "test") & (d["view"] == v_val) & np.isin(d[label], (0, 1))
                cg = lb["view_contingency_all_test_candidates"][v_key]
                self.assertEqual(cg["n_test_explicit_rows"], int(mask.sum()))
                sub = lb["test_subgroups_from_all_train_model"][v_key]
                self.assertEqual(sub["rows"], int(mask.sum()))
                if sub["evaluable"]:
                    self.assertNotIn("view_only", sub["metrics_by_arm"])
                    self.assertEqual(len(sub["metrics_by_arm"]), 4)
                    for arm, m in sub["metrics_by_arm"].items():
                        self.assertTrue(0.0 <= m["ap"] <= 1.0 and 0.0 <= m["auroc"] <= 1.0)
                        self.assertAlmostEqual(m["ap_lift"], m["ap"] / sub["prevalence"], places=12)

    def test_group_residuals_have_zero_fit_group_means(self):
        rng = np.random.default_rng(0)
        view = np.tile([0, 1], 50)
        emb = rng.normal(size=(100, 6)) + view[:, None] * 3.0
        fit = np.arange(80)
        target = np.arange(80, 100)
        r_fit = ext._group_residuals(emb, view, fit, fit)
        r_target = ext._group_residuals(emb, view, fit, target)
        np.testing.assert_allclose(r_fit[view[fit] == 0].mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(r_fit[view[fit] == 1].mean(axis=0), 0.0, atol=1e-12)
        # On target rows the exact fitted transform uses train group means (not target means).
        mu0 = emb[fit][view[fit] == 0].mean(axis=0)
        mu1 = emb[fit][view[fit] == 1].mean(axis=0)
        expected_target = emb[target] - np.where(view[target][:, None] == 1, mu1, mu0)
        np.testing.assert_allclose(r_target, expected_target, atol=1e-12)
        # When target rows share the same view distribution, residual group means still follow train mu.
        np.testing.assert_allclose(r_target[view[target] == 0].mean(axis=0),
                                   (emb[target][view[target] == 0] - mu0).mean(axis=0), atol=1e-12)

    def test_residual_and_cross_view_blocks_run(self):
        d = reproduce.synthetic_data()
        out = ext.view_strata(d, draws=12, residualize_view=True, cross_view=True)
        lb = out["per_label"]["edema"]
        self.assertIn("view_residualization_fold_internal", lb)
        self.assertEqual(len(lb["view_residualization_fold_internal"]), 4)
        self.assertIn("cross_view_transfer_cxr_only", lb)
        self.assertIn("train_PA_to_test_AP", lb["cross_view_transfer_cxr_only"])
        self.assertIn("train_AP_to_test_PA", lb["cross_view_transfer_cxr_only"])


class TestUncertaintySensitivity(unittest.TestCase):
    def test_policy_training_counts_algebra_and_fixed_test(self):
        d = reproduce.synthetic_data()
        out = ext.uncertainty_sensitivity(d, draws=24)
        train_all = d["split"] == "train"
        test_all = d["split"] == "test"
        for label in ("edema", "effusion"):
            lb = out["per_label"][label]
            y_tr = d[label][train_all]
            n_unc_tr = int(np.sum(y_tr == -1))
            pol = lb["policies_training_summary"]
            self.assertEqual(pol["U-Zeroes"]["n_train_rows"] - pol["U-Ignore"]["n_train_rows"], n_unc_tr)
            self.assertEqual(pol["U-Ones"]["n_train_rows"], pol["U-Zeroes"]["n_train_rows"])
            self.assertEqual(pol["U-Ones"]["n_train_pos"] - pol["U-Zeroes"]["n_train_pos"], n_unc_tr)
            self.assertEqual(pol["U-Ignore"]["n_train_rows"], int(np.sum(np.isin(y_tr, (0, 1)))))
            # Blank/NaN never included even in U-Ones.
            self.assertEqual(pol["U-Ones"]["n_train_pos"] + pol["U-Ones"]["n_train_neg"], pol["U-Ones"]["n_train_rows"])

            self.assertEqual(lb["fixed_explicit_test"]["rows"],
                             int(np.sum(test_all & np.isin(d[label], (0, 1)))))
            for enc in ext.ENCODERS:
                c = lb["by_arm"][f"view_plus_{enc}"]["training_mapping_contrasts_on_fixed_test"]
                for mp in ("U-Zeroes__minus__U-Ignore", "U-Ones__minus__U-Ignore"):
                    self.assertEqual(c[mp]["ap"]["holm_family_size"], 8)
                    self.assertIn("holm_p_within_8_encoder_policy_family", c[mp]["ap"])
                dist = lb["by_arm"][f"view_plus_{enc}"]["u_ignore_scores_on_test_uncertain_rows_descriptive"]
                self.assertEqual(dist["n_test_uncertain_minus1_rows"], int(np.sum(test_all & (d[label] == -1))))
            # view_only is descriptive (not in the 8-member Holm family).
            vc = lb["by_arm"]["view_only"]["training_mapping_contrasts_on_fixed_test"]["U-Ones__minus__U-Ignore"]
            self.assertNotIn("holm_p_within_8_encoder_policy_family", vc["ap"])


class TestLearningCurve(unittest.TestCase):
    def test_nested_patient_prefixes(self):
        d = reproduce.synthetic_data()
        y = d["edema"]
        train = np.flatnonzero((d["split"] == "train") & np.isin(y, (0, 1)))
        budgets = (0.05, 0.2, 0.5, 1.0)
        full_sets = []
        for r in (0, 1, 2):
            subs = ext.nested_patient_subsets(train, d["patient"], budgets, repeat=r, seed=42)
            sets = [set(s.tolist()) for _, _, s in subs]
            for i in range(len(sets) - 1):
                self.assertTrue(sets[i].issubset(sets[i + 1]))
            # All rows come from train and are explicit label rows; patients do not leak into val/test.
            for _, _, rows in subs:
                self.assertTrue(np.all(np.isin(rows, train)))
            full_sets.append(sets[-1])
        self.assertEqual(full_sets[0], full_sets[1])
        self.assertEqual(full_sets[1], full_sets[2])

    def test_learning_curve_heads_and_fixed_val(self):
        d = reproduce.synthetic_data()
        out = ext.learning_curve(d, budgets=(0.25, 0.5, 1.0), repeats=2, include_nonparametric=True)
        self.assertIn("per_label", out)
        for label in ("edema", "effusion"):
            lb = out["per_label"][label]
            self.assertEqual(lb["fixed_validation_split"]["rows"],
                             int(np.sum((d["split"] == "val") & np.isin(d[label], (0, 1)))))
            heads = {p["head"] for p in lb["points"]}
            self.assertEqual(heads, {"cv_lr", "fixed_C_lr", "proto_cos_cl2n", "shrinkage_lda"})
            for p in lb["points"]:
                self.assertGreaterEqual(p["valid_repeats"], 1)
                self.assertEqual(p["requested_repeats"], 2)
                self.assertTrue(0.0 <= p["val_ap"]["mean"] <= 1.0)
                self.assertTrue(0.0 <= p["val_auroc"]["mean"] <= 1.0)
        out_np = ext.learning_curve(d, budgets=(0.5, 1.0), repeats=1, include_nonparametric=False)
        heads_np = {p["head"] for p in out_np["per_label"]["edema"]["points"]}
        self.assertEqual(heads_np, {"cv_lr", "fixed_C_lr"})


class TestCliAndPrivacy(unittest.TestCase):
    def test_cli_smoke_stdout_json(self):
        argv = ["reproduce_extensions.py", "smoke", "--draws", "8", "--repeats", "2"]
        buf = io.StringIO()
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
            ext.main()
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["result_origin"], "synthetic_smoke")
        self.assertIn("never be cited", payload["results"]["warning"])

    def test_subprocess_archive_run_writes_0600_and_no_private_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            archive = tmp_path / "findings.npz"
            np.savez(archive, **reproduce.synthetic_data())
            out_json = tmp_path / "out" / "label_audit.json"
            proc = subprocess.run(
                [sys.executable, "-B", str(REPO_ROOT / "course" / "reproduce_extensions.py"),
                 "label_audit", str(archive), "--out-json", str(out_json)],
                cwd=REPO_ROOT, capture_output=True, text=True, timeout=60, check=True,
            )
            payload = json.loads(proc.stdout)
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload, saved)
            self.assertEqual(payload["result_origin"], "fresh_rerun_from_cache")
            self.assertEqual(payload["input"]["cache_name"], "findings.npz")
            self.assertNotIn(str(tmp_path), proc.stdout)
            self.assertEqual(oct(os.stat(out_json).st_mode & 0o777), "0o600")


if __name__ == "__main__":
    unittest.main()
