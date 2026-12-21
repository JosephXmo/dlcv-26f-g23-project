import csv, gzip, os, time
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path

BASE = Path("/mnt/i/physionet.org/files")
SYM = BASE / "symile-mimic/1.0.0"
ECHO = BASE / "mimic-iv-echo/1.0.1/structured-measurement.csv.gz"
out = Path.home() / ".private/cxr-ward-risk" / ("echo-lvef-pilot-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
out.mkdir(mode=0o700, parents=True)

sym_subjects = set()
with open(SYM / "symile_mimic_data.csv", "rt", encoding="utf-8", errors="replace", newline="") as fh:
    rd = csv.reader(fh); h = next(rd); si = h.index("subject_id")
    for row in rd:
        if len(row) > si and row[si].strip().isdigit():
            sym_subjects.add(row[si].strip())

rows_out = []
desc_counts = Counter()
numeric = Counter()
vals = defaultdict(list)
t0 = time.time()
with gzip.open(ECHO, "rt", encoding="utf-8", errors="replace", newline="") as fh:
    rd = csv.reader(fh); h = next(rd)
    idx = {n: i for i, n in enumerate(h)}
    i_s, i_dt, i_desc, i_res, i_unit = idx["subject_id"], idx["measurement_datetime"], idx["measurement_description"], idx["result"], idx["unit"]
    n = 0
    for row in rd:
        n += 1
        if len(row) <= max(i_s, i_dt, i_desc, i_res, i_unit):
            continue
        blob = (row[i_desc] + " " + row[i_type if False else i_desc]).lower()
        if "ejection" not in row[i_desc].lower() and "ejection" not in row[0].lower():
            pass
        if "ejection" not in row[i_desc].lower():
            continue
        s = row[i_s].strip()
        if s not in sym_subjects:
            continue
        desc = row[i_desc].strip()
        res = row[i_res].strip().replace(",", ".")
        desc_counts[desc] += 1
        try:
            v = float(res)
            ok = True
        except Exception:
            ok = False
        if ok:
            numeric[desc] += 1
            vals[desc].append(v)
        rows_out.append((s, row[i_dt].strip(), desc, res, row[i_unit].strip()))
print("rows_scanned:", n, "symile_lvef_rows:", len(rows_out), "seconds:", round(time.time() - t0))
for d, c in desc_counts.most_common(20):
    v = vals.get(d, [])
    if v:
        v2 = sorted(v)
        print(f"  {d!r} n={c} numeric={numeric[d]} min={v2[0]:.1f} med={v2[len(v2)//2]:.1f} max={v2[-1]:.1f}")
    else:
        print(f"  {d!r} n={c} numeric=0")

cache = out / "symile_lvef_measurements.csv"
with open(cache, "w", newline="", encoding="utf-8") as fh:
    wcsv = csv.writer(fh)
    wcsv.writerow(["subject_id", "measurement_datetime", "measurement_description", "result", "unit"])
    wcsv.writerows(rows_out)
os.chmod(cache, 0o600)
print("cache_written:", str(cache), "run_dir:", str(out))
