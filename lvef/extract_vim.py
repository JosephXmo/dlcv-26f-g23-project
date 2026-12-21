import sys, os, time
from pathlib import Path
V="/home/jukie/cxr-benchmark.XNLQM3/Vim-dd0358ad1e42701f22afbefa0717cc8825cf9f45"
sys.path[:0]=["/home/jukie/cxr-benchmark.XNLQM3", V+"/vim", V+"/mamba-1p1p1", V+"/causal-conv1d", V+"/causal-conv1d/build/lib.linux-x86_64-cpython-310", "/home/jukie/cxr-benchmark.XNLQM3/.vim-deps"]
import numpy as np, torch
from vim_encoder import load_vim
torch.set_num_threads(4)
device="cuda"
model = load_vim().cuda().eval().requires_grad_(False)
DATA = Path("/mnt/i/physionet.org/files/symile-mimic/1.0.0/data_npy")
OUT = Path(os.environ["LVEF_OUT"])
with torch.inference_mode():
    e = model(torch.zeros(2,3,224,224,device=device))
    assert tuple(e.shape)==(2,192) and torch.isfinite(e).all()
    print("vim smoke ok", flush=True)
for split in ("train","val","test"):
    if split=="test":
        hadm=np.load(DATA/"test"/"hadm_id_test.npy", allow_pickle=False)
        lab=np.load(DATA/"test"/"label_test.npy", allow_pickle=False)
        q=np.load(DATA/"test"/"label_hadm_id_test.npy", allow_pickle=False)
        idx=np.flatnonzero((lab==1)&(q==hadm)); assert len(idx)==464
    else:
        idx=np.arange(len(np.load(DATA/split/f"hadm_id_{split}.npy", allow_pickle=False)))
    hadm=np.load(DATA/split/f"hadm_id_{split}.npy", allow_pickle=False)[idx]
    imgs=np.load(DATA/split/f"cxr_{split}.npy", mmap_mode="r", allow_pickle=False)
    feats=np.empty((len(idx),192),np.float32)
    t0=time.time()
    with torch.inference_mode():
        for s in range(0,len(idx),32):
            rows=idx[s:s+32]
            raw=np.ascontiguousarray(imgs[list(rows),:,48:272,48:272])
            x=torch.from_numpy(raw).to(device)
            y=model(x).cpu().numpy()
            assert np.isfinite(y).all()
            feats[s:s+len(rows)]=y
            if s%512==0: print(f"{split}: {s+len(rows)}/{len(idx)} elapsed {time.time()-t0:.0f}s", flush=True)
    np.savez(OUT/f"emb_vim_{split}.npz", hadm_id=hadm.astype(str), row=idx, embedding=feats)
    print(split, "saved", flush=True)
print("VIM DONE")
