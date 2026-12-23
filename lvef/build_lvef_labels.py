import csv, json
from datetime import datetime
from pathlib import Path
import numpy as np

ECHO_CACHE = Path("/home/jukie/.private/cxr-ward-risk/echo-lvef-pilot-20261221T085845Z/symile_lvef_measurements.csv")
MASTER = Path("/mnt/i/physionet.org/files/symile-mimic/1.0.0/symile_mimic_data.csv")
S = Path("/mnt/i/physionet.org/files/symile-mimic/1.0.0")
OUT = Path("/home/jukie/.private/cxr-ward-risk/lvef-pilot-20261221T090243Z")

def ts(v):
    v = (v or "").strip()
    if not v: return None
    try: return datetime.fromisoformat(v.replace(" ", "T")[:19])
    except Exception:
        try: return datetime.strptime(v[:19], "%Y-%m-%d %H:%M:%S")
        except Exception: return None

split_of = {}
for split, f in (("train", "train.csv"), ("val", "val.csv"), ("test", "test.csv")):
    with open(S / f, newline="", encoding="utf-8-sig") as fh:
        rd = csv.DictReader(fh)
        if split == "test":
            for r in rd:
                if (r.get("label") or "").strip() == "1" and (r.get("hadm_id") or "").strip() == (r.get("label_hadm_id") or "").strip():
                    split_of[r["hadm_id"].strip()] = "test"
        else:
            for r in rd:
                split_of[r["hadm_id"].strip()] = split
print("split_hadm_counts:", {s: sum(1 for v in split_of.values() if v == s) for s in ("train", "val", "test")})

meta = {}
with open(MASTER, newline="", encoding="utf-8-sig") as fh:
    rd = csv.DictReader(fh)
    for r in rd:
        h = (r.get("hadm_id") or "").strip()
        if h in split_of and h not in meta:
            meta[h] = dict(subject=(r["subject_id"] or "").strip(), admit=ts(r["admittime"]), disch=ts(r["dischtime"]),
                           cxr=ts(r["cxr_StudyDateTime"]), view=(r["cxr_ViewPosition"] or "").strip())
print("meta_matched:", len(meta), "of", len(split_of))

by_subj = {}
with open(ECHO_CACHE, newline="", encoding="utf-8") as fh:
    rd = csv.DictReader(fh)
    for r in rd:
        if r["measurement_description"].strip() != "Left Ventricle - Ejection Fraction":
            continue
        try: val = float(r["result"].strip())
        except Exception: continue
        if not (0 < val <= 100): continue
        t = ts(r["measurement_datetime"])
        if t is None: continue
        by_subj.setdefault(r["subject_id"].strip(), []).append((t, val))
print("subjects_with_primary_lvef:", len(by_subj), "records:", sum(len(v) for v in by_subj.values()))

def pick(vals, lo=None, hi=None, ref=None):
    c = [(t, v) for t, v in vals if (lo is None or t >= lo) and (hi is None or t <= hi)]
    if not c: return None
    if ref is not None:
        c.sort(key=lambda x: (abs((x[0] - ref).total_seconds()), x[1]))
    else:
        c.sort()
    return c[0]

recs = []
for h, sp in sorted(split_of.items()):
    m = meta.get(h)
    if not m or not (m["admit"] and m["disch"] and m["cxr"]):
        recs.append((h, sp, "", np.nan, np.nan, np.nan, np.nan, np.nan)); continue
    vals = by_subj.get(m["subject"], [])
    w_in = pick(vals, m["admit"], m["disch"], ref=m["cxr"])
    w7 = pick(vals, m["cxr"].replace() if False else m["cxr"], None, ref=None)
    # nearest within +-7d / +-30d of cxr
    def near(days):
        c = [x for x in vals if abs((x[0] - m["cxr"]).total_seconds()) <= days * 86400]
        if not c: return None
        return min(c, key=lambda x: (abs((x[0] - m["cxr"]).total_seconds()), x[1]))
    n7, n30 = near(7), near(30)
    recs.append((h, sp, m["subject"], w_in[1] if w_in else np.nan, n7[1] if n7 else np.nan, n30[1] if n30 else np.nan,
                 (w_in[0] - m["cxr"]).total_seconds() / 3600 if w_in else np.nan, m["view"]))

for name, j in (("in_admission", 3), ("near_7d", 4), ("near_30d", 5)):
    out = {}
    for sp in ("train", "val", "test"):
        sel = [r for r in recs if r[1] == sp]
        v = [r[j] for r in sel if not np.isnan(r[j])]
        out[sp] = dict(n=len(sel), matched=len(v), le40=int(sum(1 for x in v if x <= 40)), le50=int(sum(1 for x in v if x <= 50)),
                       median=round(float(np.median(v)), 1) if v else None)
    print(name, json.dumps(out))

in_h = [r[6] for r in recs if not np.isnan(r[6])]
print("in_admission_offset_hours_quantiles:", dict(zip(("p5", "p50", "p95"),
      [round(float(q), 1) for q in np.percentile(in_h, [5, 50, 95])])) if in_h else None)

np.savez_compressed(OUT / "labels_lvef.npz",
    hadm_id=np.array([r[0] for r in recs]), split=np.array([r[1] for r in recs]), subject_id=np.array([r[2] for r in recs]),
    lvef_in=r_in if False else np.array([r[3] for r in recs], float), lvef_near7=np.array([r[4] for r in recs], float),
    lvef_near30=np.array([r[5] for r in recs], float), offset_h=np.array([r[6] for r in recs], float),
    view=np.array([r[7] for r in recs]))
print("labels_saved:", str(OUT / "labels_lvef.npz"))
