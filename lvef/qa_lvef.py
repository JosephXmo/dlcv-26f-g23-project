from pathlib import Path
import numpy as np
OUT = Path("/home/jukie/.private/cxr-ward-risk/lvef-pilot-20261221T090243Z")
ARCH = Path("/home/jukie/cxr-benchmark.XNLQM3")
for enc in ("nih","imagenet","deit","vim"):
    for split in ("train","val","test"):
        with np.load(OUT/f"emb_{enc}_{split}.npz", allow_pickle=True) as z:
            assert z["embedding"].shape[0]==z["hadm_id"].shape[0] and np.isfinite(z["embedding"]).all()
            assert len(set(z["hadm_id"].tolist()))==len(z["hadm_id"])
    print(enc, "shapes ok", {s: np.load(OUT/f"emb_{enc}_{s}.npz", allow_pickle=True)["embedding"].shape for s in ("train","val","test")})
# compare with cached ward cache on overlapping hadm
for enc in ("nih","imagenet","deit","vim"):
    w = np.load(ARCH/f"ward-{enc}.npz", allow_pickle=True)
    wh = w["hadm_id"].astype(str); we = w["embedding"].astype(float)
    for split in ("train","val","test"):
        z = np.load(OUT/f"emb_{enc}_{split}.npz", allow_pickle=True); h = z["hadm_id"].astype(str); e = z["embedding"].astype(float)
        pos = {x:i for i,x in enumerate(h)}
        sel = np.array([pos[x] for x in wh if x in pos])
        ref = np.array([we[i] for i,x in enumerate(wh) if x in pos])
        if len(sel)==0: continue
        d = np.abs(e[sel]-ref)
        print("vs ward cache", enc, split, "n", len(sel), "max_abs_diff", float(d.max()), "mean", float(d.mean()))
