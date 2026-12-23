import sys, os, time, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.functional import adaptive_avg_pool2d
from torchvision.models import DenseNet121_Weights, densenet121
from transformers import ViTConfig, ViTForImageClassification

torch.set_num_threads(4)
device = "cuda"
assert torch.cuda.is_available()
ARCHIVE = Path("/home/jukie/cxr-benchmark.XNLQM3")
DATA = Path("/mnt/i/physionet.org/files/symile-mimic/1.0.0/data_npy")
OUT = Path(os.environ["LVEF_OUT"])
assert OUT.is_dir()

nih = densenet121(num_classes=18, weights=None)
nih.features.conv0 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
state = torch.load(Path.home() / ".private/cxr-ward-risk/nih-ward.YmJ47O78/nih-state.pt", map_location="cpu", weights_only=True)
nih.load_state_dict(state, strict=True)
nih_enc = nih.features.eval().requires_grad_(False).to(device)

im_enc = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1).features.eval().requires_grad_(False).to(device)

cfg = ViTConfig(hidden_size=192, intermediate_size=768, num_attention_heads=3, num_labels=1000)
model = ViTForImageClassification(cfg)
state = torch.load(ARCHIVE / "deit-tiny.verified.bin", map_location="cpu", weights_only=True)
state.pop("vit.embeddings.position_ids", None)
model.load_state_dict(state, strict=True)
vit = model.vit.eval().requires_grad_(False).to(device)
MEAN = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
STD = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]

def enc_nih(x):
    return adaptive_avg_pool2d(nih_enc(((x[:, :1] * .229 + .485).clamp(0, 1) * 2 - 1) * 1024), 1).flatten(1)

def enc_im(x):
    return adaptive_avg_pool2d(im_enc(x), 1).flatten(1)

def enc_deit(x):
    return vit(pixel_values=(x * STD + MEAN) * 2 - 1).last_hidden_state[:, 0]

with torch.inference_mode():
    for name, fn, dim in (("nih", enc_nih, 1024), ("imagenet", enc_im, 1024), ("deit", enc_deit, 192)):
        smoke = fn(torch.zeros(2, 3, 224, 224, device=device))
        assert smoke.shape == (2, dim) and torch.isfinite(smoke).all()
        print(f"{name} smoke ok", flush=True)

def split_rows(split):
    if split == "test":
        hadm = np.load(DATA / "test" / "hadm_id_test.npy", allow_pickle=False)
        lab = np.load(DATA / "test" / "label_test.npy", allow_pickle=False)
        q = np.load(DATA / "test" / "label_hadm_id_test.npy", allow_pickle=False)
        idx = np.flatnonzero((lab == 1) & (q == hadm))
        assert len(idx) == 464 and len(set(hadm[idx].tolist())) == 464
        return idx
    return np.arange(len(np.load(DATA / split / f"hadm_id_{split}.npy", allow_pickle=False)))

for split in ("train", "val", "test"):
    idx = split_rows(split)
    hadm = np.load(DATA / split / f"hadm_id_{split}.npy", allow_pickle=False)[idx]
    imgs = np.load(DATA / split / f"cxr_{split}.npy", mmap_mode="r", allow_pickle=False)
    assert imgs.shape[1:] == (3, 320, 320)
    feats = {k: np.empty((len(idx), d), np.float32) for k, d in (("nih", 1024), ("imagenet", 1024), ("deit", 192))}
    t0 = time.time()
    with torch.inference_mode():
        for s in range(0, len(idx), 32):
            rows = idx[s:s + 32]
            raw = np.ascontiguousarray(imgs[list(rows), :, 48:272, 48:272])
            x = torch.from_numpy(raw).to(device)
            for name, fn in (("nih", enc_nih), ("imagenet", enc_im), ("deit", enc_deit)):
                e = fn(x).cpu().numpy()
                assert np.isfinite(e).all()
                feats[name][s:s + len(rows)] = e
            if s % 512 == 0:
                print(f"{split}: {s + len(rows)}/{len(idx)} elapsed {time.time()-t0:.0f}s", flush=True)
    for name in feats:
        np.savez(OUT / f"emb_{name}_{split}.npz", hadm_id=hadm.astype(str), row=idx, embedding=feats[name])
    print(f"{split} saved; elapsed {time.time()-t0:.0f}s", flush=True)
print("DONE")
