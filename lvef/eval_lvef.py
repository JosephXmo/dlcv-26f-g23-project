#!/usr/bin/env python3
"""LVEF evaluation for frozen CXR embeddings (v2: leakage-free CV + weighted bootstrap).

Run on the private LVEF run directory (no patient-level data is written out):
  python3 -B lvef/eval_lvef.py lvef_in 40 --out-dir /private/lvef-run
  python3 -B lvef/eval_lvef.py lvef_in 50 --out-dir /private/lvef-run

Required / optional flags:
  --out-dir DIR       private LVEF run directory containing labels_lvef.npz and
                      emb_{nih,imagenet,deit,vim}_{train,val,test}.npz (required)
  --out-json PATH     explicit destination for the aggregate JSON (default:
                      <out-dir>/<label_col>_le<threshold>.aggregate.json, e.g.
                      lvef_in_le40.aggregate.json, matching lvef/results/)
  --bootstrap N       paired patient-cluster bootstrap draws (default 2000)
  --seed S            CV and bootstrap seed (default 42)

CPU-only: reuses the cached embedding .npz files and fits scikit-learn logistic
regression probes; no GPU feature re-extraction is needed.

Fixes relative to the 2026-12-21 run (see COLLAB.md section 7 review):
  1. StandardScaler for embeddings is fit INSIDE each training fold of
     StratifiedGroupKFold during C tuning, never on the full training split.
     Projection (view) stays unscaled, matching the original feature layout.
  2. Paired patient-cluster bootstrap resamples patient clusters with replacement
     and passes cluster multiplicities as sample_weight to AP/AUROC/Brier metrics,
     instead of discarding multiplicities with `keep = w > 0`.

Only aggregate metrics and counts are serialized. To reproduce historical
numbers, check out the previous commit; results here will differ by design.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
GRID = (0.0001, 0.001, 0.01, 0.1, 1.0)
ENC = ("nih", "imagenet", "deit", "vim")
EVALUATION_VERSION = "2-fold-scaler-weighted-cluster-bootstrap"


def load_data(lab_col: str, threshold: int, out_dir: Path) -> dict:
    """Load private labels and embeddings into split dicts (read-only)."""
    if out_dir is None:
        raise ValueError("out_dir is required (private LVEF run directory)")
    out_dir = Path(out_dir)
    with np.load(out_dir / "labels_lvef.npz", allow_pickle=True) as z:
        labels = {k: z[k] for k in z.files}
    data = {}
    for s in ("train", "val", "test"):
        mask = (labels["split"] == s) & np.isfinite(labels[lab_col])
        data[s] = {
            "hadm": labels["hadm_id"][mask],
            "subj": labels["subject_id"][mask],
            "lvef": labels[lab_col][mask],
            "y": (labels[lab_col][mask] <= threshold).astype(int),
            "view": labels["view"][mask],
        }
    for s in ("train", "val", "test"):
        for enc in ENC:
            with np.load(out_dir / f"emb_{enc}_{s}.npz", allow_pickle=True) as z:
                hadm = z["hadm_id"].astype(str)
                emb = z["embedding"].astype(float)
            pos = {h: i for i, h in enumerate(hadm)}
            missing = [h for h in data[s]["hadm"] if str(h) not in pos]
            if missing:
                raise ValueError(f"{s}: {len(missing)} hadm_ids missing from emb_{enc}_{s}.npz")
            idx = np.array([pos[str(h)] for h in data[s]["hadm"]], dtype=int)
            data[s][enc] = emb[idx]
    _validate_splits(data)
    return data


def _validate_splits(data: dict) -> None:
    """Check label classes, patient-disjoint splits and embedding shapes."""
    patient_sets = {}
    for s in ("train", "val", "test"):
        y = np.asarray(data[s]["y"])
        if y.ndim != 1 or len(y) < 5:
            raise ValueError(f"{s}: expected a 1D label vector with >= 5 rows")
        if np.unique(y).size != 2:
            raise ValueError(f"{s}: both label classes (0 and 1) are required")
        subj = np.asarray(data[s]["subj"])
        if len(subj) != len(y):
            raise ValueError(f"{s}: subject_id length does not match y")
        patient_sets[s] = set(subj.tolist())
        for enc in ENC:
            arr = np.asarray(data[s][enc], dtype=float)
            if arr.ndim != 2 or arr.shape[0] != len(y) or not np.isfinite(arr).all():
                raise ValueError(f"{s}.{enc}: embedding must be finite with shape (len(y), D)")
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = patient_sets[s1] & patient_sets[s2]
        if overlap:
            raise ValueError(f"{s1} and {s2} share {len(overlap)} patients; splits must be patient-disjoint")


def view_matrix(split: dict) -> np.ndarray:
    return (split["view"] == "AP").astype(float).reshape(-1, 1)


def fit_fold_scaler(emb: np.ndarray, fit_idx: np.ndarray) -> StandardScaler:
    """Fit embedding scaler on the fold-fitting rows only."""
    return StandardScaler().fit(emb[fit_idx])


def stack_view_and_embedding(emb: np.ndarray, view: np.ndarray) -> np.ndarray:
    """Concatenate unscaled AP/PA indicator with (already scaled) embeddings.

    Keeping the 0/1 AP indicator unscaled matches the original LVEF script's
    feature layout exactly; only embedding StandardScaler fitting moves inside CV.
    """
    return np.column_stack((view, emb))


def metrics(y: np.ndarray, p: np.ndarray, sample_weight: np.ndarray | None = None) -> dict:
    return {
        "ap": float(average_precision_score(y, p, sample_weight=sample_weight)),
        "auroc": float(roc_auc_score(y, p, sample_weight=sample_weight)),
        "brier": float(brier_score_loss(y, p, sample_weight=sample_weight)),
    }


def _fit_logreg(c: float, x: np.ndarray, y: np.ndarray, seed: int) -> LogisticRegression:
    return LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=seed).fit(x, y)


def select_c_cv(
    emb: np.ndarray,
    view: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    grid=GRID,
    seed: int = SEED,
) -> tuple[float, list[float], list[tuple[np.ndarray, np.ndarray]]]:
    """5-fold patient-grouped CV with scaler fit only on each fold's fitting rows."""
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(view, y, groups))
    cv_scores = []
    for a, b in folds:
        scaler = fit_fold_scaler(emb, a)
        xa = stack_view_and_embedding(scaler.transform(emb[a]), view[a])
        xb = stack_view_and_embedding(scaler.transform(emb[b]), view[b])
        row = []
        for c in grid:
            est = _fit_logreg(c, xa, y[a], seed)
            row.append(average_precision_score(y[b], est.predict_proba(xb)[:, 1]))
        cv_scores.append(row)
    mean_cv = np.mean(cv_scores, axis=0).tolist()
    best_c = grid[int(np.argmax(mean_cv))]
    return best_c, mean_cv, folds


def cluster_bootstrap_deltas(
    y: np.ndarray,
    subj: np.ndarray,
    baseline_pred: np.ndarray,
    arm_predictions: dict[str, np.ndarray],
    draws: int = 2000,
    seed: int = SEED,
) -> tuple[dict[str, np.ndarray], int, int]:
    """Paired patient-cluster bootstrap with replacement.

    Each draw samples len(groups) clusters with replacement. A cluster drawn k
    times contributes its rows with sample_weight = k to every metric. All arms
    share the same draws, so deltas are paired.
    """
    groups, inv = np.unique(subj, return_inverse=True)
    n_groups = len(groups)
    rng = np.random.default_rng(seed)
    deltas = {arm: [] for arm in arm_predictions}
    valid = 0
    skipped = 0

    for _ in range(draws):
        counts = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)
        row_weights = counts[inv]
        keep = row_weights > 0
        if not keep.any():
            skipped += 1
            continue
        w = row_weights[keep].astype(float)
        yk = y[keep]
        pos_w = float(w[yk == 1].sum())
        neg_w = float(w[yk == 0].sum())
        if pos_w <= 0 or neg_w <= 0:
            skipped += 1
            continue
        base = metrics(yk, baseline_pred[keep], sample_weight=w)
        for arm, pred in arm_predictions.items():
            cur = metrics(yk, pred[keep], sample_weight=w)
            deltas[arm].append((cur["ap"] - base["ap"], cur["auroc"] - base["auroc"]))
        valid += 1

    return {arm: np.asarray(rows, dtype=float) for arm, rows in deltas.items()}, valid, skipped


def evaluate_splits(
    data: dict,
    label_column: str = "lvef_in",
    threshold: int = 40,
    bootstrap: int = 2000,
    seed: int = SEED,
    grid=GRID,
) -> dict:
    """Evaluate view-only and four frozen-encoder probes on loaded split dicts."""
    _validate_splits(data)
    t0 = time.time()
    tr, va, te = data["train"], data["val"], data["test"]
    info = {}
    for s in ("train", "val", "test"):
        y_s = data[s]["y"]
        info[s] = {
            "n": int(len(y_s)),
            "positives": int(np.sum(y_s)),
            "prevalence": round(float(np.mean(y_s)), 4),
            "patients": int(len(set(data[s]["subj"]))),
        }

    vtr, vva, vte = view_matrix(tr), view_matrix(va), view_matrix(te)
    result = {
        "evaluation_version": EVALUATION_VERSION,
        "label_column": label_column,
        "threshold": threshold,
        "counts": info,
        "seed": seed,
        "grid": list(grid),
        "scaler_protocol": "embedding StandardScaler fit inside each CV fold (view indicator unscaled); final scaler fit on training split only",
        "view_c": 1.0,
    }

    # View-only reference keeps C=1.0 as in the historical protocol.
    est_view = _fit_logreg(1.0, vtr, tr["y"], seed)
    pred_view_val = est_view.predict_proba(vva)[:, 1]
    pred_view_test = est_view.predict_proba(vte)[:, 1]
    result["view"] = {
        "selected_c": 1.0,
        "val": metrics(va["y"], pred_view_val),
        "test": metrics(te["y"], pred_view_test),
    }

    test_preds = {"view": pred_view_test}
    for enc in ENC:
        best_c, mean_cv, _ = select_c_cv(
            tr[enc], vtr, tr["y"], tr["subj"], grid=grid, seed=seed
        )
        scaler = StandardScaler().fit(tr[enc])
        xtr = stack_view_and_embedding(scaler.transform(tr[enc]), vtr)
        xva = stack_view_and_embedding(scaler.transform(va[enc]), vva)
        xte = stack_view_and_embedding(scaler.transform(te[enc]), vte)
        est = _fit_logreg(best_c, xtr, tr["y"], seed)
        pva = est.predict_proba(xva)[:, 1]
        pte = est.predict_proba(xte)[:, 1]
        test_preds[enc] = pte
        result[enc] = {
            "selected_c": best_c,
            "mean_cv_ap": dict(zip([str(c) for c in grid], [float(v) for v in mean_cv])),
            "val": metrics(va["y"], pva),
            "test": metrics(te["y"], pte),
        }
        print(f"fitted {enc}: C={best_c} elapsed={time.time() - t0:.1f}s", flush=True)

    arm_arrays = {enc: test_preds[enc] for enc in ENC}
    boot, valid, skipped = cluster_bootstrap_deltas(
        te["y"], te["subj"], pred_view_test, arm_arrays, draws=bootstrap, seed=seed
    )
    result["bootstrap_draws"] = bootstrap
    result["bootstrap_valid"] = valid
    result["bootstrap_skipped_single_class"] = skipped
    result["bootstrap_method"] = "patient-cluster resampling with replacement; sample_weight = multiplicity"

    for enc in ENC:
        d = boot[enc]
        result[enc]["paired_test_vs_view"] = {
            "ap": {
                "delta": float(result[enc]["test"]["ap"] - result["view"]["test"]["ap"]),
                "ci": np.percentile(d[:, 0], [2.5, 97.5]).tolist(),
            },
            "auroc": {
                "delta": float(result[enc]["test"]["auroc"] - result["view"]["test"]["auroc"]),
                "ci": np.percentile(d[:, 1], [2.5, 97.5]).tolist(),
            },
        }

    from scipy.stats import spearmanr

    result["spearman_test"] = {
        arm: float(spearmanr(test_preds[arm], te["lvef"]).statistic)
        for arm in ("view", *ENC)
    }
    result["runtime_seconds"] = round(time.time() - t0, 1)
    return result


def evaluate(
    lab_col: str = "lvef_in",
    threshold: int = 40,
    bootstrap: int = 2000,
    out_dir: Path | None = None,
    seed: int = SEED,
) -> dict:
    """Load private inputs and run v2 evaluation."""
    data = load_data(lab_col, threshold, out_dir=out_dir)
    return evaluate_splits(data, lab_col, threshold, bootstrap=bootstrap, seed=seed)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label_col", nargs="?", default="lvef_in")
    parser.add_argument("threshold", nargs="?", type=int, default=40)
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="private run directory with labels_lvef.npz and emb_*.npz"
    )
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out-json", type=Path, default=None, help="explicit aggregate JSON destination")
    args = parser.parse_args(argv)
    if args.bootstrap < 1:
        parser.error("--bootstrap must be >= 1")

    result = evaluate(
        args.label_col,
        args.threshold,
        bootstrap=args.bootstrap,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    out_json = args.out_json or (
        args.out_dir / f"{args.label_col}_le{args.threshold}.aggregate.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        os.chmod(out_json, 0o600)
    except OSError:
        pass
    print(f"wrote aggregate JSON: {out_json}")
    print(
        f"version={result['evaluation_version']} bootstrap_valid={result['bootstrap_valid']}/"
        f"{result['bootstrap_draws']} skipped={result['bootstrap_skipped_single_class']}"
    )
    for enc in ("view", *ENC):
        ap_ci = result[enc].get("paired_test_vs_view", {}).get("ap", {}).get("ci")
        auc_ci = result[enc].get("paired_test_vs_view", {}).get("auroc", {}).get("ci")
        print(
            f"  {enc:8s} AP={result[enc]['test']['ap']:.4f} AUROC={result[enc]['test']['auroc']:.4f} "
            f"dAP_CI={ap_ci} dAUROC_CI={auc_ci}"
        )


if __name__ == "__main__":
    main()
