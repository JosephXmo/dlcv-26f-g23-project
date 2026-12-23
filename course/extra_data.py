"""Run the public Open-i Indiana pixel/embedding pilot: python -B course/extra_data.py.

Download only the pinned NLM subset and TorchVision weights if not already cached.
The archive stays outside the repository; read only its public radiograph PNGs.
No reports, masks, identifiers, or per-image results are used as outputs.
"""

import hashlib
import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import PIL
import torch
import torchvision
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path.home() / '.cache'
SOURCE = 'https://data.lhncbc.nlm.nih.gov/public/chest-xray/indiana.zip'
SOURCE_SHA256 = 'ebbeb9b01077839f2aed2925260ec8bd17a95416afcacfca5b775923a478387e'
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
WEIGHTS_SHA256 = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
BATCH_SIZE = 8


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def cached(path, url, digest):
    path = path.resolve()
    if path.is_relative_to(ROOT):
        raise ValueError('Public inputs must be cached outside the repository')
    if not path.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as out:
            temp = Path(out.name)
            try:
                with urlopen(url, timeout=90) as response:
                    copyfileobj(response, out)
                out.flush()
                if sha256(temp) != digest:
                    raise ValueError(f'SHA-256 mismatch for download: {path.name}')
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    elif sha256(path) != digest:
        raise ValueError(f'SHA-256 mismatch for cached {path.name}; remove it before retrying')
    return path


@torch.inference_mode()
def measure(archive, checkpoint):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = resnet18(weights=None).cpu()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.fc = nn.Identity()
    model.eval().requires_grad_(False)
    preprocess = WEIGHTS.transforms()
    dim = []
    means = []
    original = []
    darkened = []
    lut = [9 * value // 10 for value in range(256)]
    with ZipFile(archive) as source:
        images = sorted(name for name in source.namelist()
                        if PurePosixPath(name).parent == PurePosixPath('indiana/CXR_png')
                        and name.endswith('.png'))
        if len(images) != 55 or len(set(images)) != 55:
            raise ValueError('Expected 55 unique PNG members from the published subset')
        for start in range(0, len(images), BATCH_SIZE):
            inputs, darker_inputs = [], []
            for name in images[start:start + BATCH_SIZE]:
                with source.open(name) as stream, Image.open(stream, formats=['PNG']) as image:
                    if image.mode != 'L':
                        raise ValueError('Expected 8-bit grayscale pixels')
                    pixels = np.asarray(image)
                    if pixels.min() == pixels.max():
                        raise ValueError('Unexpected flat image')
                    dim.append(image.size)
                    means.append(float(pixels.mean() / 255))
                    inputs.append(preprocess(image.convert('RGB')))
                    darker_inputs.append(preprocess(image.point(lut).convert('RGB')))
            original.append(model(torch.stack(inputs)))
            darkened.append(model(torch.stack(darker_inputs)))

    original, darkened = torch.cat(original), torch.cat(darkened)
    widths, heights = zip(*dim)
    norms = original.norm(dim=1)
    dark_norms = darkened.norm(dim=1)
    if (original.shape != (55, 512) or darkened.shape != original.shape
            or not torch.isfinite(norms).all() or not torch.isfinite(dark_norms).all()
            or (norms <= 0).any() or (dark_norms <= 0).any()):
        raise ValueError('Expected 55 finite nonzero 512-dimensional embeddings per condition')
    unit = original / norms[:, None]
    same = (unit * (darkened / dark_norms[:, None])).sum(dim=1)
    i, j = torch.triu_indices(len(images), len(images), offset=1)
    different = (unit @ unit.T)[i, j]
    return {
        'images': len(images),
        'native_width_px_min_max': [min(widths), max(widths)],
        'native_height_px_min_max': [min(heights), max(heights)],
        'native_mean_intensity_0_to_1': round(float(np.mean(means)), 6),
        'finite_nonzero_embeddings_per_condition': len(images),
        'embedding_dimension': original.shape[1],
        'same_image_pairs': same.numel(),
        'distinct_image_pairs': different.numel(),
        'median_original_vs_darkened_cosine': round(float(same.median()), 6),
        'median_distinct_original_images_cosine': round(float(different.median()), 6),
    }


def main():
    archive = cached(CACHE / 'dlcv-course-extra' / 'indiana.zip', SOURCE, SOURCE_SHA256)
    checkpoint = cached(CACHE / 'torch/hub/checkpoints/resnet18-f37072fd.pth',
                        WEIGHTS.url, WEIGHTS_SHA256)
    summary = {
        'source_url': SOURCE,
        'source_sha256': SOURCE_SHA256,
        'checkpoint': 'ResNet18_Weights.IMAGENET1K_V1',
        'checkpoint_url': WEIGHTS.url,
        'checkpoint_sha256': WEIGHTS_SHA256,
        'versions': {'numpy': np.__version__, 'pillow': PIL.__version__,
                     'torch': torch.__version__, 'torchvision': torchvision.__version__},
        **measure(archive, checkpoint),
    }
    output = ROOT / 'outputs/course-extra-data/summary.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n'
    output.write_text(text, encoding='utf-8')
    print(text, end='')


if __name__ == '__main__':
    main()
