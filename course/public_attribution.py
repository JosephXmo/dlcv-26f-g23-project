"""Render two licensed teaching images using a converted public NIH DenseNet state_dict."""

import argparse
import base64
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement

import matplotlib as mpl
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models


SIZE, PATCH, STRIDE = 224, 48, 16
ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ('Pulmonary edema', 'public-edema.jpg', 4, 'Frank Gaillard / Radiopaedia',
     'https://commons.wikimedia.org/wiki/File:Pulmonary_oedema.jpg', 'CC BY-SA 3.0',
     'f1ee1057459efcf1dd9b3eb1d52d099fd9b404af2b097ed8b3d088f36d2f56e8'),
    ('Pleural effusion', 'Effusion.png', 7, 'James Heilman, MD',
     'https://commons.wikimedia.org/wiki/File:Effusion.png', 'CC BY-SA 4.0',
     '3c4ee039449a7ca3752d85c76ca30bdc0fe78fa7e9c9ccd2bb161859893d0516'),
)


def load_image(path):
    with Image.open(path) as raw:
        source = raw.convert('RGB')
    resized = source.convert('L')
    resized.thumbnail((SIZE, SIZE), Image.Resampling.BILINEAR)
    x, y = (SIZE - resized.width) // 2, (SIZE - resized.height) // 2
    frame = Image.new('L', (SIZE, SIZE))
    frame.paste(resized, (x, y))
    pixels = torch.from_numpy(np.asarray(frame, dtype=np.float32))
    return source, pixels[None, None] * (2048.0 / 255.0) - 1024.0, (x, y, resized.width, resized.height)


def explain(model, image, index, probe=None):
    def score(fmap):
        if probe is None:
            return model.classifier(fmap.mean((-2, -1)))[:, index]
        return F.adaptive_avg_pool2d(fmap, 1).flatten(1).double() @ probe

    def features(batch):
        fmap = model.features(batch)
        return F.relu(fmap, inplace=False) if probe is None else fmap

    fmap = features(image.requires_grad_())
    target = score(fmap)[0]
    gradient, = torch.autograd.grad(target, fmap)
    cam = (fmap * gradient.mean((-2, -1), keepdim=True)).sum(1, keepdim=True).relu()
    positions = list(product(range(0, SIZE - PATCH + 1, STRIDE), repeat=2))
    with torch.no_grad():
        if probe is None:
            torch.testing.assert_close(target, model(image)[0, index])
        else:
            torch.testing.assert_close(gradient[0, :, 0, 0].double(), probe / (fmap.shape[-1] * fmap.shape[-2]), rtol=1e-6, atol=1e-12)
        drops = []
        for batch in range(0, len(positions), 16):
            group = positions[batch:batch + 16]
            perturbed = image.repeat(len(group), 1, 1, 1)
            for sample, (y, x) in zip(perturbed, group):
                region = sample[:, y:y + PATCH, x:x + PATCH]
                region.fill_(region.mean())
            drops.extend((target - score(features(perturbed))).tolist())
    counts = np.zeros((SIZE, SIZE), dtype=np.int32)
    scores = np.zeros_like(counts, dtype=np.float64)
    for (y, x), drop in zip(positions, drops):
        scores[y:y + PATCH, x:x + PATCH] += drop
        counts[y:y + PATCH, x:x + PATCH] += 1
    native = cam.detach().numpy().squeeze()
    expanded = F.interpolate(cam, (SIZE, SIZE), mode='bilinear', align_corners=False).detach().numpy().squeeze()
    assert len(drops) == 144 and counts.min() > 0
    assert np.isfinite([target.item(), *drops, *native.ravel()]).all()
    peak = int(np.argmax(drops))
    return native, expanded, scores / counts, positions[peak], drops, target.item()


def raster(array):
    return Image.fromarray(np.uint8(np.round(np.clip(array, 0, 1) * 255)))


def overlay(image, normalized, cmap, alpha):
    rgb = np.repeat(image[..., None], 3, axis=-1)
    return raster(rgb * (1 - alpha[..., None]) + cmap(normalized)[..., :3] * alpha[..., None])


def write_plate(out, results, comparison=False):
    mx = Element('mxfile', host='app.diagrams.net')
    diagram = SubElement(mx, 'diagram', id='public-cxr', name='Public chest radiograph attribution')
    root = SubElement(SubElement(diagram, 'mxGraphModel', page='0', grid='0'), 'root')
    SubElement(root, 'mxCell', id='0')
    SubElement(root, 'mxCell', id='1', parent='0')

    def cell(value, style, x, y, w, h):
        item = SubElement(root, 'mxCell', id=str(len(root)), vertex='1', parent='1', value=value, style=style)
        SubElement(item, 'mxGeometry', x=str(x), y=str(y), width=str(w), height=str(h), **{'as': 'geometry'})

    def label(text, x, y, w, h, size, bold=False, fill='none', color='#173047'):
        cell(text, f'text;html=1;strokeColor=none;fillColor={fill};fontColor={color};align=center;'
                   f'verticalAlign=middle;fontFamily=Arial;fontSize={size};fontStyle={int(bold)};', x, y, w, h)

    def picture(image, x, y, w, h):
        encoded = BytesIO()
        image.save(encoded, format='PNG')
        data = base64.b64encode(encoded.getvalue()).decode()
        cell('', f'shape=image;imageAspect=0;image=data:image/png,{data};', x, y, w, h)

    heads = ('NIH', 'Group 23') if comparison else ('NIH',)
    width = 396 + 820 * len(heads)
    label('PUBLIC CHEST RADIOGRAPHS  /  ' + ('HEAD COMPARISON' if comparison else 'TWO TEACHING EXAMPLES'),
          0, 0, width, 58, 26, True, '#173047', '#ffffff')
    label('Original radiograph', 0, 67, 396, 34, 23, True)
    hot, div = mpl.colormaps['magma'], mpl.colormaps['RdBu_r']

    def tile(image, x, y):
        iw, ih = image.size
        scale = min(396 / iw, 275 / ih)
        dw, dh = round(iw * scale), round(ih * scale)
        picture(image, x + (396 - dw) // 2, y + (275 - dh) // 2, dw, dh)

    for i, r in enumerate(results):
        heading = 108 + i * 370
        label(f"{chr(65+i)}  |  {r['target']} output", 0, heading, width, 36, 22, True, '#eaf2f5')
        y0 = heading + 42
        tile(r['original'], 0, y0)
        label(f"{r['credit']}  ·  {r['license']}", 0, y0 + 278, 396, 30, 19 if comparison else 16)

    footer = 850
    step = np.linspace(0, 1, 396)[None, :].repeat(16, axis=0)
    for j, head in enumerate(heads):
        col = 410 + 820 * j
        maps = [r[head] for r in results]
        cam_max = max(m['native'].max() for m in maps)
        occ_max = np.ceil(10 * max(np.abs(m['occlusion']).max() for m in maps)) / 10
        prefix = head + ' · ' if comparison else ''
        label(prefix + 'Grad-CAM', col, 67, 396, 34, 23, True)
        label(prefix + 'Occlusion', col + 410, 67, 396, 34, 23, True)
        for i, (r, m) in enumerate(zip(results, maps)):
            x, y, w, h = r['frame']
            area = (slice(y, y + h), slice(x, x + w))
            gray = r['input'][area]
            grad = m['cam'][area] / (cam_max or 1)
            occ = m['occlusion'][area] / (occ_max or 1)
            y0 = 150 + i * 370
            tile(overlay(gray, grad, hot, .72 * grad), col, y0)
            tile(overlay(gray, (occ + 1) / 2, div, .72 * np.abs(occ)), col + 410, y0)
            label(f"CAM peak: {m['native'].max():.3g}", col, y0 + 278, 396, 30, 21)
            label(f"Max window drop: {max(m['drops']):+.2f}", col + 410, y0 + 278, 396, 30, 19)
        for x, cmap, ends, signed in (
            (col, hot, ('0', f'{cam_max:.3g}', 'Grad-CAM · raw'), False),
            (col + 410, div, (f'−{occ_max:.1f}', f'+{occ_max:.1f}', 'Mean logit drop · blue: rise | red: drop'), True),
        ):
            colorbar = cmap(step)[..., :3] if signed or cam_max else np.full((16, 396, 3), .85)
            picture(raster(colorbar), x, footer, 396, 16)
            label(ends[0], x, footer + 15, 65, 24, 19)
            label(ends[1], x + 331, footer + 15, 65, 24, 19)
            if signed:
                label('0', x + 165, footer + 15, 66, 24, 19)
            label(ends[2], x, footer + 39, 396, 24, 18)
    label('Public teaching images only · not lesion masks or a clinical validation', 0, 921, width, 31, 18, True, '#eaf2f5')
    label('Sources: commons.wikimedia.org/wiki/File:Pulmonary_oedema.jpg  |  commons.wikimedia.org/wiki/File:Effusion.png',
          0, 955, width, 22, 16)
    label('Resized with attribution overlays · Figure: CC BY-SA 4.0 (creativecommons.org/licenses/by-sa/4.0/)',
          0, 977, width, 22, 16)
    name = 'public-probe-comparison' if comparison else 'public-attribution'
    ElementTree(mx).write(out / f'{name}.drawio', encoding='utf-8', xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--probe-weights', type=Path, help='Private array of verified spatial weights, edema then effusion')
    args = parser.parse_args()
    probes = None
    if args.probe_weights:
        weights = np.load(args.probe_weights, allow_pickle=False)
        if weights.shape != (2, 1024) or not np.isfinite(weights).all():
            raise ValueError('Expected two finite 1024-channel probe vectors')
        probes = torch.as_tensor(weights, dtype=torch.float64)
    out = ROOT / 'outputs' / 'extended-report'
    torch.set_num_threads(2)
    checkpoint_digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_digest != '6de2881c8ba931121267a0a22c6142608c775577f9d2984aa44aaa4c2f96dba7':
        raise ValueError('Expected the converted public TorchXRayVision NIH checkpoint')
    model = models.densenet121(num_classes=18)
    model.features.conv0 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location='cpu'))
    model.eval().requires_grad_(False)
    results, summaries = [], []
    for i, (target, name, index, credit, source, license_, expected) in enumerate(CASES):
        path = args.images / name
        digest = sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise ValueError(f'Unexpected public input bytes: {name}')
        original, image, frame = load_image(path)
        panel = dict(target=target, original=original, input=(image.numpy().squeeze() + 1024) / 2048,
                     frame=frame, credit=credit, license=license_)
        info = dict(target=target, source=source, source_sha256=digest, credit=credit, license=license_,
                    source_size=original.size, model_frame_xywh=frame)
        heads = [('NIH', None)] if probes is None else [('NIH', None), ('Group 23', probes[i])]
        for head, weights in heads:
            native, cam, occlusion, peak, drops, score = explain(model, image, index, weights)
            panel[head] = dict(native=native, cam=cam, occlusion=occlusion, drops=drops)
            metrics = dict(cam_shape=native.shape, cam_min=float(native.min()), cam_peak=float(native.max()),
                           max_drop=max(drops), min_drop=min(drops), max_window_top_left_yx=peak, windows=len(drops))
            if weights is None:
                metrics['logit'] = score
            if probes is None:
                info.update(metrics)
                np.savez_compressed(out / f'public-attribution-{index}.npz', gradcam=native, occlusion=occlusion,
                                    window_drops=np.asarray(drops).reshape(12, 12))
            else:
                info[head] = metrics
        if probes is not None:
            a, b = [panel[head]['drops'] for head, _ in heads]
            info['window_rank_spearman'] = float(spearmanr(a, b).statistic)
        results.append(panel)
        summaries.append(info)
    write_plate(out, results, comparison=probes is not None)
    name = 'public-probe-comparison' if probes is not None else 'public-attribution'
    (out / f'{name}.json').write_text(json.dumps(dict(model='densenet121-res224-nih',
        checkpoint_sha256=checkpoint_digest, torch=torch.__version__,
        input_size=SIZE, window=PATCH, stride=STRIDE, cases=summaries), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
