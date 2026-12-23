#!/usr/bin/env python3
"""Synthetic unit tests for lvef/eval_lvef.py (no private data required).

Run from repository root:
    python3 -B -m unittest discover -s lvef -p 'test_*.py'
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("eval_lvef", HERE / "eval_lvef.py")
eval_lvef = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(eval_lvef)


def reference_weighted_metrics(y, p, w):
    idx = np.repeat(np.arange(len(y)), w.astype(int))
    return {
        "ap": float(average_precision_score(y[idx], p[idx])),
        "auroc": float(roc_auc_score(y[idx], p[idx])),
        "brier": float(brier_score_loss(y[idx], p[idx])),
    }


class TestFoldScaler(unittest.TestCase):
    def test_scaler_fits_only_fold_rows_and_leaves_view_unscaled(self) -> None:
        emb = np.array(
            [
                [1.0, 10.0],
                [3.0, 30.0],
                [1000.0, -5000.0],  # held-out outlier must not shift the scaler
                [2000.0, 9000.0],
            ],
            dtype=float,
        )
        view = np.array([[0.0], [1.0], [1.0], [0.0]])
        fit_idx = np.array([0, 1])
        scorer_idx = np.array([2, 3])
        scaler = eval_lvef.fit_fold_scaler(emb, fit_idx)
        np.testing.assert_allclose(scaler.mean_, emb[fit_idx].mean(axis=0))
        xa = eval_lvef.stack_view_and_embedding(scaler.transform(emb[fit_idx]), view[fit_idx])
        xb = eval_lvef.stack_view_and_embedding(scaler.transform(emb[scorer_idx]), view[scorer_idx])
        np.testing.assert_allclose(xa[:, 0], [0.0, 1.0])
        np.testing.assert_allclose(xb[:, 0], [1.0, 0.0])
        # Mean of fitting rows in scaled space is zero.
        np.testing.assert_allclose(xa[:, 1:].mean(axis=0), [0.0, 0.0], atol=1e-12)

    def test_cv_folds_are_patient_grouped_and_c_is_selected(self) -> None:
        rng = np.random.default_rng(0)
        n = 200
        subj = np.repeat(np.arange(40), 5)
        y = np.repeat(rng.binomial(1, 0.3, size=40), 5)
        emb = rng.normal(size=(n, 4)) + 0.5 * y[:, None]
        view = rng.binomial(1, 0.4, size=(n, 1)).astype(float)
        best_c, mean_cv, folds = eval_lvef.select_c_cv(
            emb, view, y, subj, grid=(0.01, 0.1), seed=42
        )
        self.assertIn(best_c, (0.01, 0.1))
        self.assertEqual(len(mean_cv), 2)
        self.assertEqual(len(folds), 5)
        for a, b in folds:
            self.assertFalse(set(subj[a]) & set(subj[b]))


class TestClusterBootstrap(unittest.TestCase):
    def test_sample_weight_equals_explicit_row_replication(self) -> None:
        y = np.array([0, 0, 1, 1, 0, 1])
        p = np.array([0.1, 0.3, 0.8, 0.6, 0.4, 0.2])
        w = np.array([2, 0, 1, 3, 0, 2])
        weighted = eval_lvef.metrics(y, p, sample_weight=w)
        replicated = reference_weighted_metrics(y, p, w)
        for key in ("ap", "auroc", "brier"):
            self.assertAlmostEqual(weighted[key], replicated[key], places=12)

    def test_cluster_bootstrap_matches_explicit_replication_draw_by_draw(self) -> None:
        # Deliberately uneven cluster sizes to catch w>0 multiplicity drops.
        cluster_sizes = [6, 1, 4, 2, 7, 3, 5, 1, 4, 2]
        subj = np.repeat(np.arange(len(cluster_sizes)), cluster_sizes)
        n = len(subj)
        y = np.zeros(n, dtype=int)
        # Make two clusters single-class-friendly and others mixed; ensure positives exist.
        rng = np.random.default_rng(123)
        for c in range(len(cluster_sizes)):
            rows = np.flatnonzero(subj == c)
            y[rows] = rng.binomial(1, 0.3, size=len(rows))
        y[0] = 1
        y[1] = 0
        baseline = rng.uniform(0.05, 0.95, size=n)
        arm = np.clip(baseline + 0.2 * y + rng.normal(0, 0.1, size=n), 0, 1)
        draws, seed = 120, 7

        got_deltas, got_valid, got_skipped = eval_lvef.cluster_bootstrap_deltas(
            y, subj, baseline, {"nih": arm}, draws=draws, seed=seed
        )
        got = got_deltas["nih"]

        groups, inv = np.unique(subj, return_inverse=True)
        cluster_rows = [np.flatnonzero(inv == i) for i in range(len(groups))]
        rng_ref = np.random.default_rng(seed)
        ref_rows = []
        ref_valid = ref_skipped = 0
        for _ in range(draws):
            drawn = rng_ref.integers(len(groups), size=len(groups))
            rep = np.concatenate([cluster_rows[c] for c in drawn])
            yk = y[rep]
            if np.unique(yk).size < 2:
                ref_skipped += 1
                continue
            d_ap = average_precision_score(yk, arm[rep]) - average_precision_score(yk, baseline[rep])
            d_auc = roc_auc_score(yk, arm[rep]) - roc_auc_score(yk, baseline[rep])
            ref_rows.append((d_ap, d_auc))
            ref_valid += 1

        self.assertEqual(got_valid, ref_valid)
        self.assertEqual(got_skipped, ref_skipped)
        self.assertGreater(got_valid, 0)
        np.testing.assert_allclose(got, np.asarray(ref_rows), atol=1e-12, rtol=1e-12)

    def test_weighted_draws_differ_from_legacy_presence_only(self) -> None:
        # On clusters with very unequal sizes, binary w>0 weighting is not equivalent.
        subj = np.repeat(np.arange(8), [20, 2, 18, 1, 15, 3, 12, 1])
        n = len(subj)
        y = (np.arange(n) % 3 == 0).astype(int)
        baseline = np.linspace(0.05, 0.95, n)
        arm = np.clip(baseline + 0.05 * (np.arange(n) % 5), 0, 1)
        new_d, new_valid, _ = eval_lvef.cluster_bootstrap_deltas(
            y, subj, baseline, {"nih": arm}, draws=200, seed=11
        )
        # Legacy presence-only recompute under the same draws.
        groups, inv = np.unique(subj, return_inverse=True)
        rng = np.random.default_rng(11)
        legacy = []
        for _ in range(200):
            w = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))[inv]
            keep = w > 0
            legacy.append(
                (
                    average_precision_score(y[keep], arm[keep]) - average_precision_score(y[keep], baseline[keep]),
                    roc_auc_score(y[keep], arm[keep]) - roc_auc_score(y[keep], baseline[keep]),
                )
            )
        self.assertEqual(new_valid, len(legacy))
        self.assertFalse(np.allclose(new_d["nih"], np.asarray(legacy)))


class TestEndToEndSynthetic(unittest.TestCase):
    def test_evaluate_splits_outputs_only_aggregate_values(self) -> None:
        rng = np.random.default_rng(42)

        def make_split(n, n_patients, signal_scale, patient_offset):
            subj = np.repeat(np.arange(n_patients) + patient_offset, n // n_patients)
            y = np.repeat(rng.binomial(1, 0.25, size=n_patients), n // n_patients)
            view = rng.binomial(1, 0.5, size=n).astype(float)
            out = {
                "hadm": np.array([f"hadm{i}" for i in range(n)]),
                "subj": subj,
                "y": y,
                "lvef": np.where(y == 1, 35.0, 55.0) + rng.normal(0, 2, size=n),
                "view": np.where(view == 1, "AP", "PA"),
            }
            for enc in eval_lvef.ENC:
                strength = signal_scale if enc == "nih" else 0.0
                out[enc] = rng.normal(size=(n, 6)) + strength * y[:, None]
            return out

        data = {
            "train": make_split(400, 80, 1.2, 0),
            "val": make_split(100, 20, 1.2, 1000),
            "test": make_split(150, 30, 1.2, 2000),
        }
        with contextlib.redirect_stdout(io.StringIO()):
            res = eval_lvef.evaluate_splits(
                data, label_column="lvef_in", threshold=40, bootstrap=150, seed=42, grid=(0.01, 0.1)
            )
        self.assertEqual(res["evaluation_version"], eval_lvef.EVALUATION_VERSION)
        self.assertEqual(res["counts"]["test"]["n"], 150)
        self.assertGreater(res["bootstrap_valid"], 100)
        self.assertEqual(res["view"]["selected_c"], 1.0)
        for enc in eval_lvef.ENC:
            self.assertIn(res[enc]["selected_c"], (0.01, 0.1))
            for metric in ("ap", "auroc"):
                lo, hi = res[enc]["paired_test_vs_view"][metric]["ci"]
                self.assertLess(lo, hi)
        # Serialization must work and contain no per-row arrays.
        text = json.dumps(res)
        self.assertIn('"paired_test_vs_view"', text)

    def test_evaluate_splits_rejects_patient_overlap_across_splits(self) -> None:
        rng = np.random.default_rng(3)

        def mk(n, subj_offset):
            return {
                "subj": np.repeat(np.arange(n // 2) + subj_offset, 2),
                "y": np.tile([0, 1], n // 2),
                **{enc: rng.normal(size=(n, 3)) for enc in eval_lvef.ENC},
            }

        data = {"train": mk(40, 0), "val": mk(20, 100), "test": mk(20, 0)}
        with self.assertRaises(ValueError):
            eval_lvef.evaluate_splits(data, bootstrap=20)

    def test_cli_loads_npz_aligns_hadm_ids_and_writes_aggregate_json(self) -> None:
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            rows = {"train": 200, "val": 60, "test": 80}
            hadms, splits, subjs, ys, views = [], [], [], [], []
            for s, n in rows.items():
                for i in range(n):
                    hadms.append(f"{s}-{i}")
                    splits.append(s)
                    subjs.append(f"{s}-p{i // 2}")
                    ys.append(i % 2)
                    views.append("AP" if i % 3 == 0 else "PA")
            np.savez(
                run_dir / "labels_lvef.npz",
                hadm_id=np.array(hadms),
                split=np.array(splits),
                subject_id=np.array(subjs),
                lvef_in=np.where(np.array(ys) == 1, 32.0, 58.0),
                view=np.array(views),
            )
            for enc in eval_lvef.ENC:
                for s, n in rows.items():
                    # Store embeddings in shuffled order to exercise hadm_id alignment.
                    emb_hadms = [f"{s}-{i}" for i in range(n)]
                    emb = rng.normal(size=(n, 5))
                    perm = rng.permutation(n)
                    np.savez(
                        run_dir / f"emb_{enc}_{s}.npz",
                        hadm_id=np.array(emb_hadms)[perm],
                        embedding=emb[perm],
                    )
            out_json = run_dir / "custom_le40.json"
            with contextlib.redirect_stdout(io.StringIO()):
                eval_lvef.main(
                    [
                        "lvef_in",
                        "40",
                        "--out-dir",
                        str(run_dir),
                        "--out-json",
                        str(out_json),
                        "--bootstrap",
                        "60",
                    ]
                )
            self.assertTrue(out_json.is_file())
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(saved["counts"]["test"]["n"], 80)
            self.assertEqual(saved["bootstrap_draws"], 60)
            # Output JSON filename convention matches lvef/results/ when --out-json omitted.
            out_dir_2 = run_dir / "second"
            out_dir_2.mkdir()
            for fname in run_dir.glob("*.npz"):
                (out_dir_2 / fname.name).write_bytes(fname.read_bytes())
            with contextlib.redirect_stdout(io.StringIO()):
                eval_lvef.main(["lvef_in", "40", "--out-dir", str(out_dir_2), "--bootstrap", "30"])
            self.assertTrue((out_dir_2 / "lvef_in_le40.aggregate.json").is_file())


if __name__ == "__main__":
    unittest.main()
