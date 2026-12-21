import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

OUT = Path("/home/jukie/.private/cxr-ward-risk/lvef-pilot-20261221T090243Z")
SEED = 42
GRID = (0.0001, 0.001, 0.01, 0.1, 1.0)
ENC = ("nih", "imagenet", "deit", "vim")

def load(lab_col):
    with np.load(OUT / "labels_lvef.npz", allow_pickle=True) as z:
        L = {k: z[k] for k in z.files}
    rows = {}
    for s in ("train", "val", "test"):
        m = (L["split"] == s) & np.isfinite(L[lab_col])
        rows[s] = dict(hadm=L["hadm_id"][m], subj=L["subject_id"][m], y=(L[lab_col][m] <= 40).astype(int),
                       lvef=L[lab_col][m], view=L["view"][m])
    for s in ("train", "val", "test"):
        for enc in ENC:
            with np.load(OUT / f"emb_{enc}_{s}.npz", allow_pickle=True) as z:
                hadm = z["hadm_id"].astype(str); emb = z["embedding"].astype(float)
            pos = {h: i for i, h in enumerate(hadm)}
            idx = np.array([pos[h] for h in rows[s]["hadm"]])
            rows[s][enc] = emb[idx]
    return rows

def metrics(y, p):
    return dict(ap=float(average_precision_score(y, p)), auroc=float(roc_auc_score(y, p)), brier=float(brier_score_loss(y, p)))

def evaluate(lab_col="lvef_in", threshold=40, bootstrap=2000):
    t0 = time.time()
    with np.load(OUT / "labels_lvef.npz", allow_pickle=True) as z:
        L = {k: z[k] for k in z.files}
    data = {}
    for s in ("train", "val", "test"):
        m = (L["split"] == s) & np.isfinite(L[lab_col])
        data[s] = dict(hadm=L["hadm_id"][m], subj=L["subject_id"][m], lvef=L[lab_col][m],
                       y=(L[lab_col][m] <= threshold).astype(int), view=L["view"][m])
    for s in ("train", "val", "test"):
        for enc in ENC:
            with np.load(OUT / f"emb_{enc}_{s}.npz", allow_pickle=True) as z:
                hadm = z["hadm_id"].astype(str); emb = z["embedding"].astype(float)
            pos = {h: i for i, h in enumerate(hadm)}
            data[s][enc] = emb[np.array([pos[h] for h in data[s]["hadm"]])]
    tr, va, te = data["train"], data["val"], data["test"]
    info = {s: dict(n=int(len(data[s]["y"])), positives=int(data[s]["y"].sum()),
                    prevalence=round(float(data[s]["y"].mean()), 4), patients=int(len(set(data[s]["subj"])))) for s in ("train", "val", "test")}
    view = lambda d: (d["view"] == "AP").astype(float).reshape(-1, 1)
    scalers = {enc: StandardScaler().fit(tr[enc]) for enc in ENC}
    X = {"view": (view(tr), view(va), view(te))}
    for enc in ENC:
        X[enc] = (np.column_stack((view(tr), scalers[enc].transform(tr[enc]))),
                  np.column_stack((view(va), scalers[enc].transform(va[enc]))),
                  np.column_stack((view(te), scalers[enc].transform(te[enc]))))
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X["view"][0], tr["y"], tr["subj"]))
    result = {"label_column": lab_col, "threshold": threshold, "counts": info, "seed": SEED, "grid": GRID}
    preds = {"val": {}, "test": {}}
    for arm in ("view", *ENC):
        xtr, xva, xte = X[arm]
        if arm == "view":
            est = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000).fit(xtr, tr["y"])
            preds["val"][arm] = est.predict_proba(xva)[:, 1]; preds["test"][arm] = est.predict_proba(xte)[:, 1]
            result[arm] = {"val": metrics(va["y"], preds["val"][arm]), "test": metrics(te["y"], preds["test"][arm])}
            continue
        cv = []
        for a, b in folds:
            row = []
            for c in GRID:
                est = LogisticRegression(C=c, solver="lbfgs", max_iter=2000).fit(xtr[a], tr["y"][a])
                row.append(average_precision_score(tr["y"][b], est.predict_proba(xtr[b])[:, 1]))
            cv.append(row)
        mean_cv = np.mean(cv, axis=0)
        best = GRID[int(np.argmax(mean_cv))]
        est = LogisticRegression(C=best, solver="lbfgs", max_iter=2000).fit(xtr, tr["y"])
        preds["val"][arm] = est.predict_proba(xva)[:, 1]; preds["test"][arm] = est.predict_proba(xte)[:, 1]
        result[arm] = {"selected_c": best, "mean_cv_ap": dict(zip(map(str, GRID), map(float, mean_cv))),
                       "val": metrics(va["y"], preds["val"][arm]), "test": metrics(te["y"], preds["test"][arm])}
        print("fitted", arm, best, round(time.time() - t0, 1), flush=True)
    # paired patient bootstrap on test vs view
    subj = te["subj"]; y = te["y"]
    groups, inv = np.unique(subj, return_inverse=True)
    rng = np.random.default_rng(SEED)
    deltas = {arm: [] for arm in ENC}
    valid = 0
    for _ in range(bootstrap):
        w = np.bincount(rng.integers(len(groups), size=len(groups)), minlength=len(groups))[inv]
        keep = w > 0
        if len(np.unique(y[keep])) < 2: continue
        valid += 1
        base = metrics(y[keep], preds["test"]["view"][keep])
        for arm in ENC:
            cur = metrics(y[keep], preds["test"][arm][keep])
            deltas[arm].append([cur["ap"] - base["ap"], cur["auroc"] - base["auroc"]])
    result["bootstrap_valid"] = valid
    for arm in ENC:
        d = np.array(deltas[arm])
        result[arm]["paired_test_vs_view"] = {
            "ap": {"delta": result[arm]["test"]["ap"] - result["view"]["test"]["ap"], "ci": np.percentile(d[:, 0], [2.5, 97.5]).tolist()},
            "auroc": {"delta": result[arm]["test"]["auroc"] - result["view"]["test"]["auroc"], "ci": np.percentile(d[:, 1], [2.5, 97.5]).tolist()}}
    # Spearman of mean prediction vs LVEF (test): rank corr
    from scipy.stats import spearmanr
    result["spearman_test"] = {arm: float(spearmanr(preds["test"][arm], te["lvef"]).statistic) for arm in ("view", *ENC)}
    result["runtime_seconds"] = round(time.time() - t0, 1)
    return result

if __name__ == "__main__":
    lab = sys.argv[1] if len(sys.argv) > 1 else "lvef_in"
    thr = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    res = evaluate(lab, thr)
    name = f"lvef-{lab}-le{thr}.aggregate.json"
    (OUT / name).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(res, indent=2)[:4000])
