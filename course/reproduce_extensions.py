#!/usr/bin/env python3
"""From-cache CPU extensions for the frozen CXR linear-probe benchmark.

Pure NumPy + scikit-learn (no GPU, no pixel data, no new labels needed). This
module *reads* ``reproduce.py`` and reuses its validation, scaling, tuning and
prediction functions; it never modifies ``reproduce.py`` and never changes the
main benchmark protocol.

Modes (run from repository root; archive is the local ``findings.npz`` cache):
  python3 -B course/reproduce_extensions.py label_audit /private/findings.npz
  python3 -B course/reproduce_extensions.py encoder_pairwise /private/findings.npz --draws 2000
  python3 -B course/reproduce_extensions.py view_strata /private/findings.npz --draws 2000 --cross-view
  python3 -B course/reproduce_extensions.py view_strata /private/findings.npz --residualize-view --draws 2000
  python3 -B course/reproduce_extensions.py uncertainty_sensitivity /private/findings.npz --draws 2000
  python3 -B course/reproduce_extensions.py learning_curve /private/findings.npz --repeats 8
  python3 -B course/reproduce_extensions.py smoke   # synthetic only; prints JSON with result_origin=synthetic_smoke

Add ``--out-json /private/path/result.aggregate.json`` to also write an atomic
aggregate JSON file (chmod 0600). Standard output is always the aggregate JSON.

Privacy and reporting rules:
  * Only aggregate statistics, fixed-size CIs/quantiles, library C values and
    counts are returned. Per-row IDs, embeddings, predictions and bootstrap
    sample arrays are never placed in the output payload.
  * AP is ``sklearn.metrics.average_precision_score`` (rectangular-step AP), never
    trapezoidal PR AUC. AP depends on prevalence; we always report prevalence and
    AP lift where relevant, and use AUROC for cross-stratum comparisons.
  * Bootstrap CIs are nominal (unadjusted) percentile CIs from shared
    patient-cluster draws; pre-specified families report Holm-adjusted p-values
    alongside them (we do not call nominal CIs "simultaneous CIs").
  * The benchmark test set (and, after model selection, val) has been inspected
    before; results from these secondary analyses are exploratory.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import tempfile

import numpy as np
import sklearn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

if __package__:
    from . import reproduce
else:
    import reproduce

SEED = reproduce.SEED
GRID = reproduce.GRID
ENCODERS = reproduce.ENCODERS
FINDINGS = reproduce.FINDINGS
SPLITS = reproduce.SPLITS
METRICS = reproduce.METRICS
SCHEMA_VERSION = "reproduce-ext/1.0"

DEFAULT_PRIMARY_PAIRS = (
    ("view_plus_imagenet", "view_plus_nih"),
    ("view_plus_deit", "view_plus_vim"),
)
UNCERTAINTY_POLICIES = ("U-Ignore", "U-Zeroes", "U-Ones")
DEFAULT_BUDGETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)

# Keys that would imply row-level data or raw identifier lists.
_FORBIDDEN_KEYS = {
    "row_id", "patients", "hadm_id", "subject_id", "study_id", "dicom_id",
    "predictions", "y_true", "y_test", "row_indices", "bootstrap_samples",
    "embedding", "embeddings",
}


def _assert_aggregate(payload):
    """Recursively guard against non-finite numbers, IDs or embedded row arrays."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in _FORBIDDEN_KEYS or key == "patient":
                raise ValueError(f"Forbidden non-aggregate key in output: {key}")
            _assert_aggregate(value)
    elif isinstance(payload, (list, tuple)):
        if payload and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in payload):
            if len(payload) > 64:
                raise ValueError("Numeric lists longer than 64 are not aggregate summaries")
        for value in payload:
            _assert_aggregate(value)
    elif isinstance(payload, (float, np.floating)):
        if not math.isfinite(float(payload)):
            raise ValueError(f"Non-finite float in aggregate output: {payload}")


def _clean_float(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite metric value: {value}")
    return value


def _wilson_ci(k, n, z=1.959963984540054):
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def _cramers_v(observed):
    table = np.asarray(observed, dtype=np.float64)
    total = table.sum()
    if total <= 0 or min(table.shape) < 2:
        return None
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / total
    active = expected > 0
    chi2 = float(((table[active] - expected[active]) ** 2 / expected[active]).sum())
    dof_factor = min(table.shape[0] - 1, table.shape[1] - 1)
    return _clean_float(math.sqrt(chi2 / (total * dof_factor))) if dof_factor > 0 else None


def holm_adjust(p_values):
    """Holm step-down FWER-adjusted p-values (monotone in sorted order, capped at 1)."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or p.size == 0 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("holm_adjust expects a nonempty 1D array of p-values in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    adjusted_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i in range(m):
        running_max = max(running_max, min(1.0, (m - i) * sorted_p[i]))
        adjusted_sorted[i] = min(1.0, running_max)
    out = np.empty(m, dtype=np.float64)
    out[order] = adjusted_sorted
    return [_clean_float(v) for v in out]


def bh_adjust(p_values):
    """Benjamini-Hochberg adjusted q-values (exploratory family only)."""
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or p.size == 0 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("bh_adjust expects a nonempty 1D array of p-values in [0, 1]")
    m = p.size
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    q_sorted = np.minimum(1.0, sorted_p * m / np.arange(1, m + 1))
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    out = np.empty(m, dtype=np.float64)
    out[order] = q_sorted
    return [_clean_float(v) for v in out]


def grouped_folds(y, rows, patient, *, preferred=5, min_splits=3, seed=SEED):
    """Deterministic grouped CV with fixed-seed 5->3 fold fallback (never re-rolls seed).

    Returns (folds, n_splits_used). Never draws a new split to hide single-class
    held-out folds; if both requested sizes fail the preflight check, raises
    ValueError so callers can record a skipped configuration with counts.
    """
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0 or np.unique(y[rows]).size != 2:
        raise ValueError("subset must be nonempty and contain both classes")
    if np.unique(patient[rows]).size < min_splits:
        raise ValueError(f"subset has fewer than {min_splits} independent patients")
    sizes = [preferred] if preferred == min_splits else [preferred, min_splits]
    for k in sizes:
        if np.unique(patient[rows]).size < k:
            continue
        cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        folds, ok = [], True
        for a_pos, b_pos in cv.split(rows, y[rows], patient[rows]):
            a, b = rows[a_pos], rows[b_pos]
            if not len(a) or not len(b):
                ok = False
                break
            if np.unique(y[a]).size != 2 or np.unique(y[b]).size != 2:
                ok = False
                break
            if np.intersect1d(patient[a], patient[b]).size:
                raise ValueError("grouped fold leaked a patient between fit and held-out rows")
            folds.append((a, b))
        if ok:
            return folds, k
    raise ValueError(f"no valid patient-grouped CV at {sizes} folds for subset size {rows.size}")


def _paired_matrix_bootstrap(y, patient, predictions, draws, *, seed=SEED):
    """Single-pass patient-cluster paired bootstrap over a shared set of arms.

    Draws patient clusters once per iteration, skips single-class draws before
    computing any metric (consistent across every arm and metric), and computes
    each arm's metric once per draw. Returns (point, sample_arrays, meta); the
    returned sample arrays are internal only and never written to JSON.
    """
    y = np.asarray(y)
    patient = np.asarray(patient)
    if draws < 1:
        raise ValueError("At least one bootstrap draw is required")
    arms = list(predictions)
    if len(arms) < 1 or any(len(predictions[a]) != len(y) for a in arms):
        raise ValueError("predictions must be nonempty and length-matched to y")
    _, inv = np.unique(patient, return_inverse=True)
    n_clusters = int(inv.max()) + 1
    clusters = [np.flatnonzero(inv == i) for i in range(n_clusters)]
    point = {arm: {m: _clean_float(metric(y, predictions[arm])) for m, metric in METRICS.items()} for arm in arms}
    samples = {m: np.empty((draws, len(arms)), dtype=np.float64) for m in METRICS}
    rng = np.random.default_rng(seed)
    valid = 0
    for _ in range(draws):
        ix = np.concatenate([clusters[i] for i in rng.integers(n_clusters, size=n_clusters)])
        if np.unique(y[ix]).size != 2:
            continue
        for j, arm in enumerate(arms):
            for m, metric in METRICS.items():
                samples[m][valid, j] = metric(y[ix], predictions[arm][ix])
        valid += 1
    if valid == 0:
        raise ValueError("No two-class patient-cluster bootstrap draws")
    samples = {m: arr[:valid] for m, arr in samples.items()}
    meta = {
        "requested_draws": int(draws),
        "valid_draws": int(valid),
        "skipped_draws": int(draws - valid),
        "method": "patient_cluster_shared_indices_matrix_pass",
        "ci_type": "percentile_unadjusted_nominal",
        "seed": int(seed),
    }
    return point, samples, meta


def _contrast_from_arrays(point_a, point_b, diff_draws):
    point_delta = point_a - point_b
    return {
        "delta": _clean_float(point_delta),
        "ci95_percentile_unadjusted": [
            _clean_float(v) for v in np.percentile(diff_draws, [2.5, 97.5])
        ],
        "p_boot_two_sided": _clean_float(
            min(1.0, 2.0 * min(float(np.mean(diff_draws <= 0)), float(np.mean(diff_draws >= 0))))
        ),
    }


def _pair_key(arm_a, arm_b):
    return f"{arm_a}__minus__{arm_b}"


def _metric_point(y, preds):
    return {arm: {m: _clean_float(fn(y, p)) for m, fn in METRICS.items()} for arm, p in preds.items()}


def _tune_on_cv(x, y, cv_folds):
    cached = []
    for a, b in cv_folds:
        xa, xb = reproduce.matrices(x, a, b)
        cached.append((xa, y[a], xb, y[b]))
    return reproduce.tune(cached)


def _baseline_arms(d, *, include_cxr_only=False):
    view = d["view"][:, None]
    arms = {"view_only": view}
    for k in ENCODERS:
        arms[f"view_plus_{k}"] = np.column_stack((view, d[k]))
    if include_cxr_only:
        for k in ENCODERS:
            arms[f"cxr_only_{k}"] = d[k]
    return arms


def _fit_suite_full_train(d, label, *, include_cxr_only=False):
    """Exact reproduce.py benchmark fitting for one label (returns local index splits + preds)."""
    y = d[label]
    train, val, test = reproduce.split_rows(d, y)
    hold = np.r_[val, test]
    cv = list(reproduce.folds(train, y, d["patient"]))
    arms = _baseline_arms(d, include_cxr_only=include_cxr_only)
    selected, preds = {}, {}
    for arm, x in arms.items():
        selected[arm] = _tune_on_cv(x, y, cv)
        xa, xb = reproduce.matrices(x, train, hold)
        preds[arm] = reproduce.predict(selected[arm], xa, y[train], xb)
    return {
        "y": y,
        "train": train,
        "val": val,
        "test": test,
        "selected_C": selected,
        "val_preds": {k: v[:len(val)] for k, v in preds.items()},
        "test_preds": {k: v[len(val):] for k, v in preds.items()},
    }


# ---------------------------------------------------------------------------
# 1. Label four-state audit (E0 for the two existing labels; zero training)
# ---------------------------------------------------------------------------

def label_audit(data):
    d = reproduce.validate(data, "benchmark")
    def counts_for(arr):
        n = len(arr)
        n1 = int(np.sum(arr == 1))
        n0 = int(np.sum(arr == 0))
        nm1 = int(np.sum(arr == -1))
        nnan = int(np.sum(np.isnan(arr)))
        assert n1 + n0 + nm1 + nnan == n
        explicit = n1 + n0
        prev = n1 / explicit if explicit else None
        return {
            "n_total": n,
            "n_pos_1": n1,
            "n_neg_0": n0,
            "n_uncertain_minus1": nm1,
            "n_blank_nan": nnan,
            "n_explicit": explicit,
            "explicit_retention": _clean_float(explicit / n) if n else None,
            "explicit_retention_wilson95": [_clean_float(v) for v in _wilson_ci(explicit, n)] if n else None,
            "explicit_prevalence": _clean_float(prev) if prev is not None else None,
            "uncertain_share_of_nonblank": _clean_float(nm1 / (nm1 + explicit)) if (nm1 + explicit) else None,
        }

    result = {"labels": {}, "row_key_multiplicity": {}}
    row_id, patient = d["row_id"], d["patient"]
    uniq_pat, pat_counts = np.unique(patient, return_counts=True)
    result["row_key_multiplicity"]["overall"] = {
        "rows": int(len(row_id)),
        "unique_row_id": int(np.unique(row_id).size),
        "unique_patients": int(len(uniq_pat)),
        "mean_rows_per_patient": _clean_float(pat_counts.mean()),
        "max_rows_per_patient": int(pat_counts.max()),
        "patients_with_multiple_rows": int(np.sum(pat_counts > 1)),
        "fraction_patients_with_multiple_rows": _clean_float(np.mean(pat_counts > 1)),
    }

    for label in FINDINGS:
        y = d[label]
        entry = {"by_split": {}}
        for s in SPLITS:
            s_rows = np.flatnonzero(d["split"] == s)
            ex_rows = s_rows[np.isin(y[s_rows], (0, 1))]
            pos_rows = s_rows[y[s_rows] == 1]
            by_view = {}
            for v_key, v_val in (("PA_0", 0), ("AP_1", 1)):
                v_rows = s_rows[d["view"][s_rows] == v_val]
                vc = counts_for(y[v_rows])
                v_ex = v_rows[np.isin(y[v_rows], (0, 1))]
                vc["n_patients_explicit"] = int(np.unique(patient[v_ex]).size) if len(v_ex) else 0
                vc["n_pos_patients_explicit"] = int(np.unique(patient[v_rows[y[v_rows] == 1]]).size) if len(v_rows) else 0
                by_view[v_key] = vc
            view_state_table = [
                [int(np.sum((d["view"][s_rows] == v_val) & (y[s_rows] == lv))) for lv in (1, 0, -1)]
                + [int(np.sum((d["view"][s_rows] == v_val) & np.isnan(y[s_rows])))]
                for v_val in (0, 1)
            ]
            base = counts_for(y[s_rows])
            base.update({
                "n_unique_patients_all_rows": int(np.unique(patient[s_rows]).size),
                "n_patients_explicit": int(np.unique(patient[ex_rows]).size) if len(ex_rows) else 0,
                "n_pos_patients_explicit": int(np.unique(patient[pos_rows]).size) if len(pos_rows) else 0,
                "by_view": by_view,
                "view_x_four_state_counts_order_1_0_minus1_nan": view_state_table,
                "view_four_state_cramers_v": _cramers_v(view_state_table),
            })
            entry["by_split"][s] = base

        # 4x4 joint label-state contingency per split (co-occurrence and selection overlap).
        other = "effusion" if label == "edema" else "edema"
        y2 = d[other]

        def state_mask(arr, code):
            return np.isnan(arr) if code == "nan" else (arr == int(code))

        state_codes = ("1", "0", "-1", "nan")
        joint_block = {}
        for s in SPLITS:
            s_rows = np.flatnonzero(d["split"] == s)
            matrix = [
                [int(np.sum(state_mask(y[s_rows], c1) & state_mask(y2[s_rows], c2))) for c2 in state_codes]
                for c1 in state_codes
            ]
            joint_block[s] = {
                "matrix_rows_current_label_cols_other_order_1_0_minus1_nan": matrix,
                "row_keys": list(state_codes),
                "column_keys": list(state_codes),
                "other_label": other,
                "sum_of_16_cells": int(sum(sum(row) for row in matrix)),
                "n_split_rows": int(len(s_rows)),
            }
        entry["joint_state_cells_with_other_finding"] = joint_block
        result["labels"][label] = entry
    return result


# ---------------------------------------------------------------------------
# 2. Encoder pairwise direct performance differences (E-Pair)
# ---------------------------------------------------------------------------

def encoder_pairwise(data, *, draws=2000, include_cxr_only=False,
                     primary_pairs=DEFAULT_PRIMARY_PAIRS, seed=SEED):
    d = reproduce.validate(data, "benchmark")
    if draws < 1:
        raise ValueError("draws must be >= 1")
    primary_pairs = [tuple(p) for p in primary_pairs]
    per_label = {}
    primary_p_table = {}  # label -> list of (pair_key, p_ap)

    for label in FINDINGS:
        fit = _fit_suite_full_train(d, label, include_cxr_only=include_cxr_only)
        y, test, patient = fit["y"], fit["test"], d["patient"]
        test_preds = fit["test_preds"]
        point, samples, boot_meta = _paired_matrix_bootstrap(
            y[test], patient[test], test_preds, draws, seed=seed
        )
        arms = list(test_preds)

        # All unique unordered arm pairs (includes every arm vs view_only and all 6 encoder pairs).
        contrasts = {}
        ordered_specs = [(arms[i], arms[j]) for i in range(len(arms)) for j in range(i + 1, len(arms))]
        primary_keys = {_pair_key(a, b) for a, b in primary_pairs} | {_pair_key(b, a) for a, b in primary_pairs}

        vp_arms = [f"view_plus_{k}" for k in ENCODERS]
        canon_pair_keys = [
            _pair_key(vp_arms[i], vp_arms[j])
            for i in range(len(vp_arms)) for j in range(i + 1, len(vp_arms))
        ]
        canon_p = []
        for key in canon_pair_keys:
            a, b = key.split("__minus__")
            diff = samples["ap"][:, arms.index(a)] - samples["ap"][:, arms.index(b)]
            canon_p.append(_contrast_from_arrays(0.0, 0.0, diff)["p_boot_two_sided"])
        bh_map = dict(zip(canon_pair_keys, bh_adjust(canon_p)))
        q_by_frozenset = {frozenset(k.split("__minus__")): v for k, v in bh_map.items()}

        for a, b in ordered_specs:
            ia, ib = arms.index(a), arms.index(b)
            entry = {"arm_a": a, "arm_b": b}
            for m in ("ap", "auroc"):
                diff = samples[m][:, ia] - samples[m][:, ib]
                entry[m] = _contrast_from_arrays(point[a][m], point[b][m], diff)
            entry["in_pre_specified_primary_family"] = bool(_pair_key(a, b) in primary_keys)
            entry["multiplicity"] = {}
            entry["exploratory_six_encoder_pairs_bh_q_ap"] = q_by_frozenset.get(frozenset((a, b)))
            contrasts[_pair_key(a, b)] = entry

        test_point = _metric_point(y[test], test_preds)
        val_point = _metric_point(y[fit["val"]], fit["val_preds"])
        test_block = {
            "rows": int(len(test)),
            "positives": int(np.sum(y[test] == 1)),
            "negatives": int(np.sum(y[test] == 0)),
            "prevalence": _clean_float(np.mean(y[test])),
            "metrics": test_point,
            "paired_patient_bootstrap_meta": boot_meta,
            "contrasts": contrasts,
            "primary_holm_ap": {},
        }
        primary_p_table[label] = True
        per_label[label] = {
            "selected_C": fit["selected_C"],
            "label_policy": "explicit_0_1_only (-1 and NaN excluded)",
            "protocol": {
                "view_scale": True,
                "scaler_fit": "inside each CV fold via reproduce.matrices on train fold rows",
                "c_grid": list(GRID),
                "cv": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42) via reproduce.folds",
                "fit_scope": "all explicit-label train rows",
                "note": "Identical to course/reproduce.py benchmark arms; only adds direct arm-vs-arm contrasts.",
            },
            "validation": {
                "rows": int(len(fit["val"])),
                "positives": int(np.sum(y[fit["val"]] == 1)),
                "prevalence": _clean_float(np.mean(y[fit["val"]])),
                "metrics": val_point,
            },
            "test": test_block,
        }

    # Holm adjustment across the pre-specified primary family
    flat_items = []
    for label in primary_p_table:
        tb = per_label[label]["test"]
        for a, b in primary_pairs:
            k1, k2 = _pair_key(a, b), _pair_key(b, a)
            if k1 in tb["contrasts"]:
                p_val = tb["contrasts"][k1]["ap"]["p_boot_two_sided"]
            else:
                p_val = tb["contrasts"][k2]["ap"]["p_boot_two_sided"]
            flat_items.append((label, k1 if k1 in tb["contrasts"] else k2, p_val))
    holm_vals = holm_adjust([item[2] for item in flat_items])
    for (label, ckey, _p), hp in zip(flat_items, holm_vals):
        per_label[label]["test"]["contrasts"][ckey]["multiplicity"]["pre_specified_family_holm_p_ap"] = hp
        per_label[label]["test"]["contrasts"][ckey]["multiplicity"]["family_size"] = len(primary_pairs) * len(FINDINGS)
        per_label[label]["test"]["contrasts"][ckey]["multiplicity"]["family_scope"] = "all_finding_labels_pre_specified_pairs_AP"
        per_label[label]["test"]["primary_holm_ap"][ckey] = hp

    return {
        "exploratory": True,
        "interpretation_note": (
            "Direct paired differences between arms on the SAME test rows; nominal 95% percentile CIs are "
            "unadjusted, while pre_specified_family_holm_p_ap adjusts across the pre-specified AP family. "
            "Test images were previously inspected; do not rank encoders from separate view-only CIs."
        ),
        "primary_pairs_pre_specified": [list(p) for p in primary_pairs],
        "per_label": per_label,
    }


# ---------------------------------------------------------------------------
# 3. Projection (view) shortcut and stratification audit (E-View)
# ---------------------------------------------------------------------------

def _group_residuals(emb, view, fit_rows, target_rows):
    """OLS residual of embedding on binary view with intercept (exact group-mean subtraction).

    Group means mu_0 and mu_1 are estimated ONLY on fit_rows; residuals on both
    fit_rows and target_rows are returned using those same fit_rows means.
    """
    fit_rows = np.asarray(fit_rows)
    target_rows = np.asarray(target_rows)
    v_fit = view[fit_rows]
    if not (np.any(v_fit == 0) and np.any(v_fit == 1)):
        raise ValueError("view residualization requires both view groups in fitting rows")
    mu0 = emb[fit_rows][v_fit == 0].mean(axis=0)
    mu1 = emb[fit_rows][v_fit == 1].mean(axis=0)
    t_view = view[target_rows]
    means = np.where((t_view == 1)[:, None], mu1[None, :], mu0[None, :])
    return emb[target_rows] - means


def _single_arm_subset_metrics(y_s, pat_s, preds_s, draws, seed=SEED):
    point, samples, meta = _paired_matrix_bootstrap(y_s, pat_s, preds_s, draws, seed=seed)
    prev = _clean_float(np.mean(y_s))
    arms_out = {}
    for a in preds_s:
        ia = list(preds_s).index(a)
        ap_ci = np.percentile(samples["ap"][:, ia], [2.5, 97.5])
        au_ci = np.percentile(samples["auroc"][:, ia], [2.5, 97.5])
        arms_out[a] = {
            "ap": point[a]["ap"],
            "auroc": point[a]["auroc"],
            "ap_lift": _clean_float(point[a]["ap"] / prev),
            "ap_ci95_percentile_unadjusted": [_clean_float(v) for v in ap_ci],
            "auroc_ci95_percentile_unadjusted": [_clean_float(v) for v in au_ci],
            "ap_lift_ci95_percentile_unadjusted": [_clean_float(v / prev) for v in ap_ci],
        }
    return arms_out, meta


def view_strata(data, *, draws=2000, residualize_view=False, cross_view=False, seed=SEED):
    d = reproduce.validate(data, "benchmark")
    if draws < 1:
        raise ValueError("draws must be >= 1")
    view = d["view"]
    out = {"exploratory": True, "interpretation_note": (
        "Subgroup models are fitted on all explicit-label train rows (fit_scope=all_train) and scored on "
        "fixed test PA-only or AP-only subsets. Within a single-view test subset view_only is a constant "
        "(AUROC=0.5 by construction), so it is not reported as a comparison arm and no within-stratum "
        "delta-vs-view AP is computed. Subset prevalences differ; compare AUROC or AP lift, not raw AP alone."
    ), "per_label": {}}

    for label in FINDINGS:
        fit = _fit_suite_full_train(d, label)
        y = fit["y"]
        test = fit["test"]
        patient = d["patient"]
        label_block = {
            "selected_C": fit["selected_C"],
            "label_policy": "explicit_0_1_only (-1 and NaN excluded from training/evaluation)",
            "view_contingency_all_test_candidates": {},
            "test_subgroups_from_all_train_model": {},
        }
        for v_key, v_val in (("PA_0", 0), ("AP_1", 1)):
            rows_v = test[view[test] == v_val]
            local = np.flatnonzero(view[test] == v_val)
            prev = _clean_float(np.mean(y[rows_v])) if len(rows_v) else None
            label_block["view_contingency_all_test_candidates"][v_key] = {
                "n_test_explicit_rows": int(len(rows_v)),
                "n_pos_1": int(np.sum(y[rows_v] == 1)),
                "n_neg_0": int(np.sum(y[rows_v] == 0)),
                "prevalence_explicit": prev,
                "n_pos_patients": int(np.unique(patient[rows_v[y[rows_v] == 1]]).size) if len(rows_v) else 0,
            }
            image_preds = {k: v[local] for k, v in fit["test_preds"].items() if k != "view_only"}
            if len(rows_v) and np.unique(y[rows_v]).size == 2 and draws >= 1:
                arms_out, bmeta = _single_arm_subset_metrics(y[rows_v], patient[rows_v], image_preds, draws, seed)
                label_block["test_subgroups_from_all_train_model"][v_key] = {
                    "evaluable": True,
                    "rows": int(len(rows_v)),
                    "positives": int(np.sum(y[rows_v] == 1)),
                    "negatives": int(np.sum(y[rows_v] == 0)),
                    "prevalence": prev,
                    "paired_patient_bootstrap_meta": bmeta,
                    "metrics_by_arm": arms_out,
                }
            else:
                label_block["test_subgroups_from_all_train_model"][v_key] = {
                    "evaluable": False,
                    "reason": "empty or single-class stratum in test",
                    "rows": int(len(rows_v)),
                    "positives": int(np.sum(y[rows_v] == 1)) if len(rows_v) else 0,
                }

        if residualize_view:
            label_block["view_residualization_fold_internal"] = _residual_block(d, label, draws, seed)

        if cross_view:
            label_block["cross_view_transfer_cxr_only"] = _cross_view_block(d, label, seed)

        out["per_label"][label] = label_block
    return out


def _residual_block(d, label, draws, seed):
    """res_only and view_plus_res with OLS group means fitted strictly inside each fold."""
    y, patient, view = d[label], d["patient"], d["view"]
    train, val, test = reproduce.split_rows(d, y)
    hold = np.r_[val, test]
    cv = list(reproduce.folds(train, y, patient))
    blocks = {}
    for enc in ENCODERS:
        emb = d[enc]
        # res_only: scale residual embeddings with train-only scaler
        cached_res = []
        for a, b in cv:
            ra = _group_residuals(emb, view, a, a)
            rb = _group_residuals(emb, view, a, b)
            sc = StandardScaler().fit(ra)
            cached_res.append((sc.transform(ra), y[a], sc.transform(rb), y[b]))
        c_res = reproduce.tune(cached_res)
        r_train = _group_residuals(emb, view, train, train)
        r_hold = _group_residuals(emb, view, train, hold)
        sc = StandardScaler().fit(r_train)
        pred_res = reproduce.predict(c_res, sc.transform(r_train), y[train], sc.transform(r_hold))

        # view_plus_res: concatenate raw view + residual, scale jointly via reproduce.matrices on train-fold residual matrix
        # Build per-fold aligned matrix using training-fold group means applied to union of train rows.
        # To keep fold purity exact, compute [view, scaled z_res] explicitly inside each fold.
        cached_j = []
        for a, b in cv:
            ra = _group_residuals(emb, view, a, a)
            rb = _group_residuals(emb, view, a, b)
            sc_j = StandardScaler().fit(ra)
            za, zb = sc_j.transform(ra), sc_j.transform(rb)
            xa = np.column_stack((view[a], za))
            xb = np.column_stack((view[b], zb))
            # Scale view jointly as well to mirror view_scale=True of reproduce.matrices.
            sc_all = StandardScaler().fit(xa)
            cached_j.append((sc_all.transform(xa), y[a], sc_all.transform(xb), y[b]))
        c_j = reproduce.tune(cached_j)
        j_train = np.column_stack((view[train], r_train))
        j_hold = np.column_stack((view[hold], r_hold))
        sc_jall = StandardScaler().fit(j_train)
        pred_j = reproduce.predict(c_j, sc_jall.transform(j_train), y[train], sc_jall.transform(j_hold))

        preds_test = {"res_only_" + enc: pred_res[len(val):], "view_plus_res_" + enc: pred_j[len(val):]}
        # Subset AUROC on PA and AP
        sub = {}
        for v_key, v_val in (("PA_0", 0), ("AP_1", 1)):
            local = np.flatnonzero(view[test] == v_val)
            rows_v = test[local]
            if len(rows_v) and np.unique(y[rows_v]).size == 2:
                sub[v_key] = {k: {m: _clean_float(fn(y[rows_v], p[local])) for m, fn in METRICS.items()}
                              for k, p in preds_test.items()}
        blocks[enc] = {
            "selected_C_res_only": c_res,
            "selected_C_view_plus_res": c_j,
            "residualization_fit": "OLS group means on view fitted inside each train CV fold and on full train for final fit",
            "test_overall_metrics": {k: {m: _clean_float(fn(y[test], p)) for m, fn in METRICS.items()} for k, p in preds_test.items()},
            "test_by_view_subset_metrics": sub,
        }
    return blocks


def _cross_view_block(d, label, seed):
    y, patient, view = d[label], d["patient"], d["view"]
    test_explicit = np.flatnonzero((d["split"] == "test") & np.isin(y, (0, 1)))
    out = {}
    for v_train, v_test in ((0, 1), (1, 0)):
        key = f"train_{'PA' if v_train == 0 else 'AP'}_to_test_{'PA' if v_test == 0 else 'AP'}"
        tr_pool = np.flatnonzero((d["split"] == "train") & (view == v_train))
        tr = tr_pool[np.isin(y[tr_pool], (0, 1))]
        te = test_explicit[view[test_explicit] == v_test]
        item = {
            "train_rows": int(len(tr)), "train_positives": int(np.sum(y[tr] == 1)) if len(tr) else 0,
            "test_rows": int(len(te)), "test_positives": int(np.sum(y[te] == 1)) if len(te) else 0,
            "feature_input": "embedding only (cxr_only; view is constant within training view)",
        }
        if len(te) and np.unique(y[te]).size == 2:
            item["test_prevalence"] = _clean_float(np.mean(y[te]))
        for enc in ENCODERS:
            try:
                cv_folds, k_used = grouped_folds(y, tr, patient, preferred=5, min_splits=3, seed=seed)
            except ValueError as exc:
                item[enc] = {"evaluable": False, "reason": str(exc)}
                continue
            c_best = _tune_on_cv(d[enc], y, cv_folds)
            if len(te) and np.unique(y[te]).size == 2:
                xa, xb = reproduce.matrices(d[enc], tr, te)
                p = reproduce.predict(c_best, xa, y[tr], xb)
                item[enc] = {
                    "evaluable": True, "n_splits_used": k_used, "selected_C": c_best,
                    "ap": _clean_float(METRICS["ap"](y[te], p)), "auroc": _clean_float(METRICS["auroc"](y[te], p)),
                }
            else:
                item[enc] = {"evaluable": False, "reason": "test target view stratum single class or empty",
                             "n_splits_used": k_used, "selected_C": c_best}
        out[key] = item
    return out


# ---------------------------------------------------------------------------
# 4. CheXpert -1 uncertainty mapping sensitivity (E-UQ; no T0 needed)
# ---------------------------------------------------------------------------

def _policy_train_indices(labels, train_pool, policy):
    vals = labels[train_pool]
    if policy == "U-Ignore":
        m = np.isin(vals, (0, 1))
        y = vals.astype(float)
    elif policy == "U-Zeroes":
        m = np.isin(vals, (0, 1, -1))
        y = np.where(vals == 1, 1.0, 0.0)
    elif policy == "U-Ones":
        m = np.isin(vals, (0, 1, -1))
        y = np.where(vals == 0, 0.0, 1.0)
    else:
        raise ValueError(f"Unknown policy {policy}")
    rows = train_pool[m]
    full_y = np.zeros(len(labels), dtype=np.float64)
    full_y[rows] = y[m]
    assert not np.isnan(full_y[rows]).any()
    assert np.all(np.isin(labels[rows], (0, 1, -1)))
    return rows, full_y


def _ks_stat(a, b):
    if len(a) == 0 or len(b) == 0:
        return None
    u = np.unique(np.concatenate([a, b]))
    e1 = np.searchsorted(a, u, side="right") / len(a)
    e2 = np.searchsorted(b, u, side="right") / len(b)
    return _clean_float(np.max(np.abs(e1 - e2)))


def uncertainty_sensitivity(data, *, draws=2000, seed=SEED):
    d = reproduce.validate(data, "benchmark")
    if draws < 1:
        raise ValueError("draws must be >= 1")
    out = {
        "exploratory": True,
        "reference": "Irvin et al., CheXpert (AAAI 2019), DOI 10.1609/aaai.v33i01.3301590 (U-Ignore/U-Zeroes/U-Ones training strategies)",
        "primary_design": (
            "Training-side mapping sensitivity on a FIXED explicit 0/1 test cohort. Blank/NaN is always "
            "excluded. Primary contrasts (Holm across 8 per label: 4 encoders x 2 mappings on AP) never "
            "compare raw AP across different test sets or different prevalences."
        ),
        "per_label": {},
    }
    train_pool = np.flatnonzero(d["split"] == "train")

    for label in FINDINGS:
        labels = d[label]
        test_explicit = np.flatnonzero((d["split"] == "test") & np.isin(labels, (0, 1)))
        test_uncertain = np.flatnonzero((d["split"] == "test") & (labels == -1))
        y_te = labels[test_explicit]
        patient_te = d["patient"][test_explicit]

        # Build models for all policies and arms; predict fixed explicit test + (-1) rows.
        hold = np.r_[test_explicit, test_uncertain]
        n_te = len(test_explicit)
        view = d["view"][:, None]
        base_arms = {"view_only": view, **{f"view_plus_{k}": np.column_stack((view, d[k])) for k in ENCODERS}}

        all_preds, policy_info = {}, {}
        for policy in UNCERTAINTY_POLICIES:
            tr, y_full = _policy_train_indices(labels, train_pool, policy)
            cv_folds, k_used = grouped_folds(y_full, tr, d["patient"], preferred=5, min_splits=3, seed=seed)
            policy_info[policy] = {
                "n_train_rows": int(len(tr)),
                "n_train_pos": int(np.sum(y_full[tr] == 1)),
                "n_train_neg": int(np.sum(y_full[tr] == 0)),
                "train_positive_fraction": _clean_float(np.mean(y_full[tr])),
                "n_splits_used_for_tuning": k_used,
                "selected_C": {},
            }
            for arm, x in base_arms.items():
                c_best = _tune_on_cv(x, y_full, cv_folds)
                policy_info[policy]["selected_C"][arm] = c_best
                xa, xb = reproduce.matrices(x, tr, hold)
                p = reproduce.predict(c_best, xa, y_full[tr], xb)
                all_preds[f"{policy}__{arm}"] = p

        # Paired bootstrap on fixed explicit test rows across every policy-arm prediction.
        fixed_preds = {k: p[:n_te] for k, p in all_preds.items()}
        point, samples, bmeta = _paired_matrix_bootstrap(y_te, patient_te, fixed_preds, draws, seed=seed)
        arms_list = list(fixed_preds)

        per_arm_result = {}
        for arm in ("view_only", *(f"view_plus_{k}" for k in ENCODERS)):
            arm_entry = {}
            for p_key in UNCERTAINTY_POLICIES:
                name = f"{p_key}__{arm}"
                arm_entry[p_key] = point[name]
            contrasts = {}
            for new_p in ("U-Zeroes", "U-Ones"):
                na, nb = f"{new_p}__{arm}", f"U-Ignore__{arm}"
                ia, ib = arms_list.index(na), arms_list.index(nb)
                contrasts[f"{new_p}__minus__U-Ignore"] = {
                    m: _contrast_from_arrays(
                        point[na][m], point[nb][m], samples[m][:, ia] - samples[m][:, ib]
                    )
                    for m in ("ap", "auroc")
                }
            # -1 score distribution from U-Ignore model (fixed model, descriptive).
            p_u_ignore = all_preds[f"U-Ignore__{arm}"]
            s_u = p_u_ignore[n_te:]
            s0 = p_u_ignore[:n_te][y_te == 0]
            s1 = p_u_ignore[:n_te][y_te == 1]
            dist = {
                "n_test_uncertain_minus1_rows": int(len(s_u)),
                "n_unique_uncertain_test_patients": int(np.unique(d["patient"][test_uncertain]).size) if len(test_uncertain) else 0,
            }
            if len(s_u):
                q = np.percentile(s_u, [10, 25, 50, 75, 90])
                dist.update({
                    "mean_score": _clean_float(np.mean(s_u)),
                    "quantiles_p10_p25_p50_p75_p90": [_clean_float(v) for v in q],
                    "fraction_predicted_prob_ge_0_5": _clean_float(np.mean(s_u >= 0.5)),
                    "ks_distance_vs_explicit_0": _ks_stat(s_u, s0),
                    "ks_distance_vs_explicit_1": _ks_stat(s_u, s1),
                    "explicit_0_mean_score": _clean_float(np.mean(s0)) if len(s0) else None,
                    "explicit_1_mean_score": _clean_float(np.mean(s1)) if len(s1) else None,
                })
            per_arm_result[arm] = {
                "fixed_explicit_test_metrics_by_policy": arm_entry,
                "training_mapping_contrasts_on_fixed_test": contrasts,
                "u_ignore_scores_on_test_uncertain_rows_descriptive": dist,
            }

        # Holm family: 4 encoders x 2 non-baseline mappings on Delta AP (fixed test).
        holm_pairs = []
        for enc in ENCODERS:
            arm = f"view_plus_{enc}"
            for new_p in ("U-Zeroes", "U-Ones"):
                c = per_arm_result[arm]["training_mapping_contrasts_on_fixed_test"][f"{new_p}__minus__U-Ignore"]
                holm_pairs.append((enc, new_p, c["ap"]["p_boot_two_sided"]))
        holm_vals = holm_adjust([x[2] for x in holm_pairs])
        holm_map = {(enc, new_p): hp for (enc, new_p, _p), hp in zip(holm_pairs, holm_vals)}
        for arm_entry_key, arm_entry_val in per_arm_result.items():
            if arm_entry_key.startswith("view_plus_"):
                enc = arm_entry_key[len("view_plus_"):]
                for new_p in ("U-Zeroes", "U-Ones"):
                    c = arm_entry_val["training_mapping_contrasts_on_fixed_test"][f"{new_p}__minus__U-Ignore"]
                    c["ap"]["holm_p_within_8_encoder_policy_family"] = holm_map[(enc, new_p)]
                    c["ap"]["holm_family_size"] = 8

        out["per_label"][label] = {
            "fixed_explicit_test": {
                "rows": int(n_te),
                "positives": int(np.sum(y_te == 1)),
                "negatives": int(np.sum(y_te == 0)),
                "prevalence": _clean_float(np.mean(y_te)),
                "note": "Identical rows and prevalence for every policy; same rows across all contrasts.",
            },
            "n_test_candidates_uncertain_minus1": int(len(test_uncertain)),
            "n_test_candidates_blank_nan": int(np.sum(np.isnan(labels[d["split"] == "test"]))),
            "policies_training_summary": policy_info,
            "paired_patient_bootstrap_meta": bmeta,
            "by_arm": per_arm_result,
        }
    return out


# ---------------------------------------------------------------------------
# 5. Label-efficiency learning curve on fixed val (E-LC lite; zero new pixels)
# ---------------------------------------------------------------------------

def nested_patient_subsets(train_rows, patient, budgets, *, repeat=0, seed=SEED):
    """Nested patient-level prefixes: S(f_i) subset of S(f_j) whenever f_i <= f_j.

    Pure patient random permutation without outcome stratification (unbiased,
    preserves natural label prevalence). Same permutation is reused across
    budgets and across encoders/labels (caller supplies same train_rows).
    """
    budgets = tuple(sorted(set(float(b) for b in budgets)))
    if not budgets or budgets[0] <= 0 or budgets[-1] > 1.0:
        raise ValueError("budgets must lie in (0, 1]")
    train_rows = np.asarray(train_rows, dtype=np.int64)
    uniq_patients = np.unique(patient[train_rows])
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(repeat)]).generate_state(1)[0])
    perm = rng.permutation(uniq_patients)
    n_pat = len(perm)
    out = []
    prev_k = 0
    for f in budgets:
        k = n_pat if f >= 1.0 else max(1, int(np.floor(f * n_pat)))
        k = max(k, prev_k)
        prev_k = k
        chosen = perm[:k]
        rows = train_rows[np.isin(patient[train_rows], chosen)]
        out.append((f, k, rows))
    return out


def _cl2n_prototypes(x_tr, y_tr, x_sc):
    mu = x_tr.mean(axis=0)
    z_tr = x_tr - mu
    z_sc = x_sc - mu
    z_tr = z_tr / np.maximum(np.linalg.norm(z_tr, axis=1, keepdims=True), 1e-12)
    z_sc = z_sc / np.maximum(np.linalg.norm(z_sc, axis=1, keepdims=True), 1e-12)
    c1 = z_tr[y_tr == 1].mean(axis=0)
    c0 = z_tr[y_tr == 0].mean(axis=0)
    def cos(u, v):
        return float(np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12))
    return np.array([cos(x, c1) - cos(x, c0) for x in z_sc])


def _summarize_repeat_values(vals):
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": _clean_float(arr.mean()),
        "std": _clean_float(arr.std(ddof=0)) if len(arr) > 1 else 0.0,
        "p10_p50_p90_descriptive_across_repeats": [_clean_float(v) for v in np.percentile(arr, [10, 50, 90])],
    }


def learning_curve(data, *, budgets=DEFAULT_BUDGETS, repeats=8, include_nonparametric=True,
                   seed=SEED):
    d = reproduce.validate(data, "benchmark")
    budgets = tuple(sorted(set(float(b) for b in budgets)))
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    out = {
        "exploratory": True,
        "interpretation_note": (
            "Label-efficiency curve on a FIXED explicit-label validation split (same rows and prevalence "
            "for every budget and repeat). Training subsets are nested patient-level prefixes (no label "
            "stratification). CV uses fixed-seed 5-fold StratifiedGroupKFold and falls back to 3 folds "
            "ONLY when a fold fails the two-class check (never re-rolls seed); skipped configurations are "
            "counted. Intervals across repeats are descriptive repeat-variation intervals, not CIs."
        ),
        "config": {
            "budgets": list(budgets),
            "repeats": int(repeats),
            "include_nonparametric": bool(include_nonparametric),
            "c_grid_cv": list(GRID),
            "nonparametric_heads": ["proto_cos_cl2n", "shrinkage_lda"] if include_nonparametric else [],
            "evaluation_split": "val (fixed rows across all budgets and repeats)",
        },
        "per_label": {},
    }

    for label in FINDINGS:
        y = d[label]
        train, val, _test = reproduce.split_rows(d, y)
        y_val = y[val]
        patient, view = d["patient"], d["view"]
        val_info = {
            "rows": int(len(val)), "positives": int(np.sum(y_val == 1)), "negatives": int(np.sum(y_val == 0)),
            "prevalence": _clean_float(np.mean(y_val)),
        }

        # Reference C per LR arm selected once on 100% train (fixed-C curve + diagnostic).
        lr_arms = _baseline_arms(d, include_cxr_only=False)
        full_folds, full_k = grouped_folds(y, train, patient, preferred=5, min_splits=3, seed=seed)
        c_full = {arm: _tune_on_cv(x, y, full_folds) for arm, x in lr_arms.items()}

        # Store per (budget, head, arm) valid repeat metric lists and per-repeat AP pairs.
        buckets = {}

        for r in range(repeats):
            for f, _k, sub in nested_patient_subsets(train, patient, budgets, repeat=r, seed=seed):
                n_pos_rows = int(np.sum(y[sub] == 1))
                n_pos_pat = int(np.unique(patient[sub][y[sub] == 1]).size)
                n_pat = int(np.unique(patient[sub]).size)
                counts = {
                    "n_rows": int(len(sub)), "n_pos_rows": n_pos_rows, "n_neg_rows": int(len(sub) - n_pos_rows),
                    "n_patients": n_pat, "n_pos_patients": n_pos_pat,
                }
                cv_folds, k_used, skip_reason = None, None, None
                try:
                    cv_folds, k_used = grouped_folds(y, sub, patient, preferred=5, min_splits=3, seed=seed)
                except ValueError as exc:
                    skip_reason = str(exc)

                # LR heads (need CV only for cv_lr; fixed_C still needs 5-fold? fixed_C is fixed so can fit directly!)
                for arm, x in lr_arms.items():
                    # Fixed-C fit does not depend on CV folds, only both classes in subset.
                    if np.unique(y[sub]).size == 2:
                        xa, xb = reproduce.matrices(x, sub, val)
                        p_fix = reproduce.predict(c_full[arm], xa, y[sub], xb)
                        buckets.setdefault((f, "fixed_C_lr", arm), []).append((counts, None, {
                            "ap": _clean_float(METRICS["ap"](y_val, p_fix)),
                            "auroc": _clean_float(METRICS["auroc"](y_val, p_fix)),
                        }))
                    if cv_folds is not None:
                        c_sub = _tune_on_cv(x, y, cv_folds)
                        xa, xb = reproduce.matrices(x, sub, val)
                        p_cv = reproduce.predict(c_sub, xa, y[sub], xb)
                        buckets.setdefault((f, "cv_lr", arm), []).append((counts, k_used, {
                            "ap": _clean_float(METRICS["ap"](y_val, p_cv)),
                            "auroc": _clean_float(METRICS["auroc"](y_val, p_cv)),
                        }))

                if include_nonparametric:
                    for enc in ENCODERS:
                        if np.unique(y[sub]).size != 2:
                            continue
                        x_tr, x_sc = d[enc][sub], d[enc][val]
                        p_pc = _cl2n_prototypes(x_tr, y[sub], x_sc)
                        buckets.setdefault((f, "proto_cos_cl2n", enc), []).append((counts, None, {
                            "ap": _clean_float(METRICS["ap"](y_val, p_pc)),
                            "auroc": _clean_float(METRICS["auroc"](y_val, p_pc)),
                        }))
                        sc = StandardScaler().fit(x_tr)
                        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(x_tr), y[sub])
                        p_ld = lda.predict_proba(sc.transform(x_sc))[:, 1]
                        buckets.setdefault((f, "shrinkage_lda", enc), []).append((counts, None, {
                            "ap": _clean_float(METRICS["ap"](y_val, p_ld)),
                            "auroc": _clean_float(METRICS["auroc"](y_val, p_ld)),
                        }))

        points = []
        for (f, head, arm), items in sorted(buckets.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
            counts_list = [it[0] for it in items]
            ks = [it[1] for it in items if it[1] is not None]
            aps = [it[2]["ap"] for it in items]
            aucs = [it[2]["auroc"] for it in items]
            points.append({
                "budget_fraction": float(f),
                "head": head,
                "arm": arm,
                "valid_repeats": int(len(items)),
                "requested_repeats": int(repeats),
                "mean_n_rows": _clean_float(np.mean([c["n_rows"] for c in counts_list])),
                "mean_n_pos_rows": _clean_float(np.mean([c["n_pos_rows"] for c in counts_list])),
                "mean_n_pos_patients": _clean_float(np.mean([c["n_pos_patients"] for c in counts_list])),
                "min_n_pos_patients": int(min(c["n_pos_patients"] for c in counts_list)),
                "n_splits_values_used": sorted(set(int(k) for k in ks)),
                "val_ap": _summarize_repeat_values(aps),
                "val_auroc": _summarize_repeat_values(aucs),
            })

        out["per_label"][label] = {
            "fixed_validation_split": val_info,
            "reference_C_selected_on_full_train": c_full,
            "full_train_n_splits_used": full_k,
            "note": "Points are reported for configurations with >=1 valid repeat; compare valid_repeats before interpreting low-budget means.",
            "points": points,
        }
    return out


# ---------------------------------------------------------------------------
# CLI and aggregate JSON envelope
# ---------------------------------------------------------------------------

def _sha256_file(path, chunk_size=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _envelope(subcommand, payload, *, result_origin, input_info):
    envelope = {
        "schema_version": SCHEMA_VERSION,
        "subcommand": subcommand,
        "result_origin": result_origin,
        "seed": SEED,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sklearn": sklearn.__version__,
        },
        "input": input_info,
        "results": payload,
    }
    _assert_aggregate(envelope)
    # Strict JSON serialization check (no NaN / Infinity literals).
    json.dumps(envelope, allow_nan=False)
    return envelope


def _write_out_json(path, envelope):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(envelope, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(tmp_name, path)
        os.chmod(path, 0o600)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp_name)
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "mode",
        choices=("smoke", "label_audit", "encoder_pairwise", "view_strata",
                 "uncertainty_sensitivity", "learning_curve"),
    )
    parser.add_argument("archive", type=Path, nargs="?", help="Local prepared findings.npz (benchmark cache)")
    parser.add_argument("--draws", type=int, default=2000, help="Patient-cluster bootstrap draws (default 2000)")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional aggregate-only JSON output path (chmod 0600)")
    parser.add_argument("--include-cxr-only", action="store_true",
                        help="encoder_pairwise: also fit embedding-only arms (CXR-only) alongside [view, emb]")
    parser.add_argument("--residualize-view", action="store_true",
                        help="view_strata: also run fold-internal view OLS residualization (res_only and view_plus_res)")
    parser.add_argument("--cross-view", action="store_true",
                        help="view_strata: also run cross-view transfer (train PA -> test AP and reverse, CXR-only)")
    parser.add_argument("--repeats", type=int, default=8, help="learning_curve: nested sampling repeats (default 8)")
    parser.add_argument("--budgets", type=str, default=None,
                        help="learning_curve: comma-separated fractions, e.g. 0.01,0.05,0.1,0.25,0.5,1.0")
    parser.add_argument("--no-nonparametric", action="store_true",
                        help="learning_curve: skip prototype-cosine and shrinkage-LDA reference curves")
    return parser


def run_from_args(args):
    if args.mode == "smoke":
        if args.archive is not None:
            raise ValueError("smoke takes no archive")
        if args.draws < 1 or args.repeats < 1:
            raise ValueError("draws and repeats must be >= 1")
        d = reproduce.synthetic_data()
        # Use small draws/budgets for a fast end-to-end synthetic smoke test.
        smoke_draws = min(args.draws, 64)
        smoke_budgets = (0.25, 0.5, 1.0)
        smoke_repeats = min(args.repeats, 4)
        payload = {
            "warning": "SYNTHETIC SMOKE ONLY - numbers are not real model results and must never be cited in the report",
            "label_audit": label_audit(d),
            "encoder_pairwise": encoder_pairwise(d, draws=smoke_draws),
            "view_strata": view_strata(d, draws=smoke_draws, residualize_view=True, cross_view=True),
            "uncertainty_sensitivity": uncertainty_sensitivity(d, draws=smoke_draws),
            "learning_curve": learning_curve(d, budgets=smoke_budgets, repeats=smoke_repeats),
        }
        return _envelope("smoke", payload, result_origin="synthetic_smoke",
                         input_info={"cache_name": "synthetic_data()", "archive_sha256": None})

    if args.archive is None or args.archive.suffix != ".npz" or not args.archive.is_file():
        raise ValueError("Supply an existing local .npz benchmark archive (e.g. /private/path/findings.npz)")
    if args.draws < 1:
        raise ValueError("--draws must be >= 1")
    with args.archive.open("rb") as cache_file:
        data = np.load(cache_file, allow_pickle=False)
        if isinstance(data, np.ndarray):
            raise ValueError("Expected a named-array NPZ archive, not a single NPY array")
        with data:
            arrays = {k: data[k] for k in data.files}
    input_info = {"cache_name": args.archive.name, "archive_sha256": _sha256_file(args.archive)}

    if args.mode == "label_audit":
        result = label_audit(arrays)
    elif args.mode == "encoder_pairwise":
        result = encoder_pairwise(arrays, draws=args.draws, include_cxr_only=args.include_cxr_only)
    elif args.mode == "view_strata":
        result = view_strata(arrays, draws=args.draws, residualize_view=args.residualize_view, cross_view=args.cross_view)
    elif args.mode == "uncertainty_sensitivity":
        result = uncertainty_sensitivity(arrays, draws=args.draws)
    elif args.mode == "learning_curve":
        budgets = tuple(float(x) for x in args.budgets.split(",")) if args.budgets else DEFAULT_BUDGETS
        result = learning_curve(arrays, budgets=budgets, repeats=args.repeats,
                                include_nonparametric=not args.no_nonparametric)
    else:
        raise ValueError(f"Unsupported mode: {args.mode}")
    return _envelope(args.mode, result, result_origin="fresh_rerun_from_cache", input_info=input_info)


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        envelope = run_from_args(args)
        if args.out_json is not None:
            _write_out_json(args.out_json, envelope)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(envelope, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
