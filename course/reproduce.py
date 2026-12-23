#!/usr/bin/env python3
"""From-cache evaluation for the two core CXR comparisons (NumPy + scikit-learn).

From the project root:
  python -B course/reproduce.py smoke
  python -B course/reproduce.py benchmark /absolute/path/to/prepared_findings.npz
  python -B course/reproduce.py ward /absolute/path/to/prepared_ward.npz

Use a local environment with NumPy and scikit-learn. Save each cohort as a
separate np.savez archive with the named arrays below (no pickle or object
arrays). All arrays must use the same rows in the same order, with the original
splits. Verify alignment by ID before writing the archive; shape checks cannot
detect misjoins. Keep authorized caches local and do not commit them. This
script does not extract features, construct cohorts, or download anything.
It prints aggregate JSON only. Smoke results are synthetic, not paper results.

Common keys (N rows):
  row_id       (N,) unique examination key (benchmark) or admission key (ward)
  patient      (N,) stable patient cluster key, shared across that patient's rows
               Both ID arrays use nonempty strings or integers; not names.
  split        (N,) strings: train, val, test (each patient in one split only)
  view         (N,) 0=PA, 1=AP (no other projections)
  edema, effusion (N,) report-derived labels: 0=explicit negative, 1=explicit
               positive, -1=uncertain, NaN=blank. Only 0 and 1 train/evaluate
               finding probes. Ward scoring does not require a report label.
  nih          (N,D) finite raw cached frozen NIH DenseNet121 embeddings

Benchmark only:
  imagenet, deit, vim  (N,D) finite raw cached frozen ImageNet DenseNet121,
               DeiT-Tiny and Vim-Tiny embeddings for the same examinations.
               Expected NIH/ImageNet widths: 1024; DeiT/Vim: 192 (synthetic
               inputs may be smaller). One image per examination; use the
               manuscript's matched retrieval pairs where applicable.

Ward only:
  labs         (N,L) eligible pre-index lab values (50 original train-selected
               item-unit columns); NaN=missing. Supply the preselected raw
               panel, not globally imputed, normalized or label-selected values.
  outcome      (N,) observed binary first ICU transfer or in-hospital death
               strictly after imaging through min(48 h, discharge). Supply only
               eligible ward admissions with ascertainable endpoints.

Do not substitute views, probe predictions or preprocessed arrays for cached
embeddings. Only the projection-only model uses view alone. The ward augmented
model gets exactly two NIH probe scores, never report flags, raw NIH vectors,
or ECG. Grouped CV/model preprocessing never uses validation or test rows for
fitting. Models are selected by mean AP across five grouped training folds;
both classes must occur in each tuning fold and each evaluation split. Ward
training probe scores are cross-fitted again inside each risk-tuning fold.
AP is average precision, not trapezoidal PR AUC, and depends on prevalence.
CIs use 2,000 paired percentile patient-cluster bootstrap draws on fixed test
predictions (single-class draws are skipped); they are not multiplicity-adjusted.
Exact numeric agreement requires the original rows, order, embeddings, folds
and software versions; the archive contract is not a data provenance check.
"""

import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

SEED = 42
GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
WARD_PROBE_C = 0.01
FINDINGS = ("edema", "effusion")
ENCODERS = ("nih", "imagenet", "deit", "vim")
SPLITS = ("train", "val", "test")
METRICS = {"ap": average_precision_score, "auroc": roc_auc_score}


def validate(data, mode):
    keys = ("row_id", "patient", "split", "view", *FINDINGS, "nih")
    keys += ENCODERS[1:] if mode == "benchmark" else ("labs", "outcome")
    missing = set(keys) - set(data.keys())
    if missing:
        raise ValueError(f"Missing required arrays: {', '.join(sorted(missing))}")
    d = {k: np.asarray(data[k]) for k in keys}
    n = d["split"].size
    for k in ("row_id", "patient", "split", "view", *FINDINGS, *(["outcome"] if mode == "ward" else [])):
        if d[k].shape != (n,):
            raise ValueError(f"{k} must be a length-N vector")
    for k in ("row_id", "patient"):
        if d[k].dtype.kind not in "Uiu" or (d[k].dtype.kind == "U" and np.any(np.char.strip(d[k]) == "")):
            raise ValueError(f"{k} must contain only integer or nonempty Unicode IDs")
    if np.unique(d["row_id"]).size != n:
        raise ValueError("row_id must be unique (deduplicate examinations/admissions first)")
    split = d["split"]
    if split.dtype.kind != "U" or set(split) != set(SPLITS):
        raise ValueError("split must contain only train, val and test, all nonempty")
    if sum(len(set(d["patient"][split == s])) for s in SPLITS) != np.unique(d["patient"]).size:
        raise ValueError("A patient occurs in more than one top-level split")
    for k in ("view", *FINDINGS, *(["outcome"] if mode == "ward" else [])):
        values = d[k]
        if values.dtype.kind not in "biuf":
            raise ValueError(f"{k} must be numeric")
        valid = np.isin(values, (0, 1))
        if k in FINDINGS:
            valid |= (values == -1) | np.isnan(values)
        if not valid.all():
            raise ValueError(f"{k} has invalid values")
    for k in (ENCODERS if mode == "benchmark" else ("nih", "labs")):
        x = d[k]
        if x.ndim != 2 or x.shape[0] != n or not x.shape[1] or x.dtype.kind not in "iuf":
            raise ValueError(f"{k} must be a numeric N-by-D matrix")
        if (np.isinf(x) if k == "labs" else ~np.isfinite(x)).any():
            raise ValueError(f"{k} contains invalid nonfinite values")
    return d


def both_classes(y, context):
    if np.unique(y).size != 2:
        raise ValueError(f"Both classes are required in {context}")


def folds(rows, y, patient, *, for_tuning=True):
    if np.unique(patient[rows]).size < 5:
        raise ValueError("At least five fitting patients are required for grouped CV")
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for a, b in cv.split(rows, y[rows], patient[rows]):
        if not len(a) or not len(b):
            raise ValueError("Grouped CV produced an empty fold")
        # Inner probe cross-fitting needs report labels in its fitting rows,
        # not both risk outcomes: the held-out scores are features, not metrics.
        if for_tuning:
            both_classes(y[rows[a]], "CV fitting fold")
            both_classes(y[rows[b]], "CV held-out fold")
        yield rows[a], rows[b]


def matrices(x, fit, score, labs=None):
    scaler = StandardScaler().fit(x[fit])
    a, b = scaler.transform(x[fit]), scaler.transform(x[score])
    if labs is None:
        return a, b
    la, lb = labs[fit], labs[score]
    # A never-observed fitting column cannot supply any numeric signal.
    active = (~np.isnan(la)).any(axis=0)
    if active.any():
        scale_labs = StandardScaler().fit(la[:, active])
        za, zb = scale_labs.transform(la[:, active]), scale_labs.transform(lb[:, active])
        a = np.column_stack((a, np.where(np.isnan(za), 0, za)))
        b = np.column_stack((b, np.where(np.isnan(zb), 0, zb)))
    return np.column_stack((a, np.isnan(la))), np.column_stack((b, np.isnan(lb)))


def predict(c, a, y, b):
    model = LogisticRegression(C=c, solver="lbfgs", max_iter=2000, random_state=SEED).fit(a, y)
    if model.n_iter_[0] >= model.max_iter:
        raise ValueError("Logistic regression did not converge")
    return model.predict_proba(b)[:, 1]


def tune(cached):
    cv = {c: [] for c in GRID}
    for a, ya, b, yb in cached:
        for c in GRID:
            cv[c].append(average_precision_score(yb, predict(c, a, ya, b)))
    means = {c: float(np.mean(results)) for c, results in cv.items()}
    return max(GRID, key=means.get)


def describe(y, predictions):
    return {arm: {name: float(metric(y, p)) for name, metric in METRICS.items()}
            for arm, p in predictions.items()}


def compare(y, patient, predictions, baseline, draws):
    """Resample whole patients, with identical draws for every model and metric."""
    if draws < 1:
        raise ValueError("At least one bootstrap draw is required")
    _, inv = np.unique(patient, return_inverse=True)
    clusters = [np.flatnonzero(inv == i) for i in range(int(inv.max()) + 1)]
    rng = np.random.default_rng(SEED)
    point = describe(y, predictions)
    samples = {arm: {m: [] for m in METRICS} for arm in predictions if arm != baseline}
    valid = 0
    for _ in range(draws):
        ix = np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
        if np.all(y[ix] == y[ix[0]]):
            continue
        scores = describe(y[ix], {arm: p[ix] for arm, p in predictions.items()})
        for arm, by_metric in samples.items():
            for m, values in by_metric.items():
                values.append(scores[arm][m] - scores[baseline][m])
        valid += 1
    if valid == 0:
        raise ValueError("No two-class patient bootstrap samples")
    return {"baseline": baseline, "requested_draws": draws, "valid_draws": valid,
            "difference_vs_baseline": {
                arm: {m: {"delta": point[arm][m] - point[baseline][m],
                          "ci95_percentile": np.percentile(values, [2.5, 97.5]).tolist()}
                      for m, values in by_metric.items()}
                for arm, by_metric in samples.items()}}


def held_out(y, patient, val, test, predictions, baseline, draws):
    test_y = y[test]
    return {"validation": {"rows": len(val), "positives": int(y[val].sum()),
                           "metrics": describe(y[val], {k: p[:len(val)] for k, p in predictions.items()})},
            "test": {"rows": len(test), "positives": int(test_y.sum()),
                     "prevalence": float(test_y.mean()),
                     "metrics": describe(test_y, {k: p[len(val):] for k, p in predictions.items()}),
                     "paired_patient_bootstrap": compare(test_y, patient[test],
                         {k: p[len(val):] for k, p in predictions.items()}, baseline, draws)}}


def split_rows(d, y):
    rows = tuple(np.flatnonzero((d["split"] == s) & np.isin(y, (0, 1))) for s in SPLITS)
    for idx, s in zip(rows, SPLITS):
        both_classes(y[idx], f"{s} rows after label filtering")
    return rows


def benchmark(data, draws=2000):
    d = validate(data, "benchmark")
    view = d["view"][:, None]
    arms = {"view_only": view, **{f"view_plus_{k}": np.column_stack((view, d[k])) for k in ENCODERS}}
    results = {}
    for label in FINDINGS:
        y = d[label]
        train, val, test = split_rows(d, y)
        hold = np.r_[val, test]
        cv = list(folds(train, y, d["patient"]))
        selected, predictions = {}, {}
        for arm, x in arms.items():
            def tuning_data():
                for a, b in cv:
                    xa, xb = matrices(x, a, b)
                    yield xa, y[a], xb, y[b]

            selected[arm] = tune(tuning_data())
            xa, xb = matrices(x, train, hold)
            predictions[arm] = predict(selected[arm], xa, y[train], xb)
        results[label] = {"selected_C": selected, **held_out(y, d["patient"], val, test, predictions,
                                                            "view_only", draws)}
    return results


def ward_probe_scores(d, fit, score):
    out = []
    for k in FINDINGS:
        labels = d[k]
        labeled = fit[np.isin(labels[fit], (0, 1))]
        both_classes(labels[labeled], f"ward {k} probe fitting labels")
        a, b = matrices(d["nih"], labeled, score)
        out.append(predict(WARD_PROBE_C, a, labels[labeled], b))
    return np.column_stack(out)


def ward_designs(d, fit, score):
    y, patient = d["outcome"], d["patient"]
    if np.intersect1d(patient[fit], patient[score]).size:
        raise ValueError("Ward risk fit and score patients must be disjoint")
    oof = np.full((len(y), 2), np.nan)
    for a, b in folds(fit, y, patient, for_tuning=False):
        oof[b] = ward_probe_scores(d, a, b)
    hold = ward_probe_scores(d, fit, score)
    view = d["view"][:, None]
    aug = np.column_stack((view, oof))
    aug[score, 1:] = hold
    return {"labs_plus_view": matrices(view, fit, score, labs=d["labs"]),
            "labs_plus_view_plus_two_nih_scores": matrices(aug, fit, score, labs=d["labs"])}


def ward(data, draws=2000):
    d = validate(data, "ward")
    y = d["outcome"]
    train, val, test = split_rows(d, y)
    cv = []
    for a, b in folds(train, y, d["patient"]):
        # Rebuild probe OOF features inside this risk-tuning fold. Slicing
        # globally cross-fitted training scores here would leak across folds.
        cv.append((ward_designs(d, a, b), y[a], y[b]))
    final = ward_designs(d, train, np.r_[val, test])
    selected = {arm: tune((m[arm][0], ya, m[arm][1], yb) for m, ya, yb in cv) for arm in final}
    predictions = {arm: predict(selected[arm], a, y[train], b) for arm, (a, b) in final.items()}
    return {"selected_C": selected, **held_out(y, d["patient"], val, test, predictions,
                                               "labs_plus_view", draws)}


def synthetic_data():
    """Deterministic toy inputs, with repeated patients and missing report/lab labels."""
    rng = np.random.default_rng(SEED)
    patient = np.repeat(np.arange(180), 2)
    n = len(patient)
    view = rng.integers(2, size=n)
    z = rng.normal(size=(n, 3))
    data = {"row_id": np.arange(n), "patient": patient, "split": np.repeat(SPLITS, [240, 60, 60]),
            "view": view, "outcome": (z[:, 2] > 0).astype(int), "labs": z[:, 1:].copy()}
    data["labs"][::8, 0] = np.nan
    for i, label in enumerate(FINDINGS):
        data[label] = (z[:, i] + view / 4 > 0).astype(float)
        data[label][i::7] = np.nan
        data[label][i::11] = -1
    for k in ENCODERS:
        data[k] = z + rng.normal(scale=0.3, size=z.shape)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("smoke", "benchmark", "ward"))
    parser.add_argument("archive", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        if args.mode == "smoke":
            if args.archive is not None:
                parser.error("Smoke mode takes no archive")
            d = synthetic_data()
            results = {"benchmark": benchmark(d, draws=32), "ward": ward(d, draws=32)}
        else:
            if args.archive is None or args.archive.suffix != ".npz":
                parser.error("Supply a local .npz archive of prepared aligned features")
            with args.archive.open("rb") as cache_file:
                data = np.load(cache_file, allow_pickle=False)
                if isinstance(data, np.ndarray):
                    raise ValueError("Expected a named-array NPZ archive, not a single NPY array")
                with data:
                    results = {args.mode: (benchmark if args.mode == "benchmark" else ward)(data)}
    except (ValueError, OSError, BadZipFile, EOFError) as e:
        parser.error(str(e))
    print(json.dumps({"input": "synthetic smoke only" if args.mode == "smoke" else "user-prepared cache",
                      "seed": SEED, "numpy": np.__version__, "sklearn": sklearn.__version__,
                      **results}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
