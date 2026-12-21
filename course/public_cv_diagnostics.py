"""Compare attribution resolution and masking scales on the same two public CXRs."""

import argparse
from base64 import b64encode
from hashlib import sha256
from io import BytesIO
from itertools import product
import json
from pathlib import Path
from xml.etree.ElementTree import Element, ElementTree, SubElement

import matplotlib as mpl
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import densenet121

from public_attribution import CASES, ROOT, SIZE, STRIDE, load_image, overlay

SIZES = (32, 48, 64)


@torch.inference_mode()
def diagnose(model, image, weight):
    features = model.features(image)
    raw = features[0].double().permute(1, 2, 0) @ weight
    assert raw.shape == (7, 7)
    torch.testing.assert_close(raw.mean(), features.double().mean((-2, -1))[0] @ weight)
    signed = (raw - raw.mean()) / raw.numel()
    torch.testing.assert_close(signed.sum(), signed.new_zeros(()), rtol=0, atol=1e-9)
    def score(batch):
        return F.adaptive_avg_pool2d(model.features(batch), 1).flatten(1).double() @ weight

    baseline = F.adaptive_avg_pool2d(features, 1).flatten(1).double() @ weight
    return signed.numpy(), mask_responses(image, score, SIZES, baseline)


@torch.inference_mode()
def mask_responses(image, score, sizes, baseline=None):
    if baseline is None:
        baseline = score(image)
    assert baseline.shape == (1,) and torch.isfinite(baseline).all()
    maps = {}
    for size in sizes:
        starts = range(0, SIZE - size + 1, STRIDE)
        windows = list(product(starts, repeat=2))
        values = []
        for start in range(0, len(windows), 16):
            group = windows[start:start + 16]
            inputs = image.repeat(len(group), 1, 1, 1)
            for modified, (y, x) in zip(inputs, group):
                patch = modified[:, y:y + size, x:x + size]
                patch.fill_(patch.mean())
            values.extend((baseline[0] - score(inputs)).tolist())
        total = np.zeros((SIZE, SIZE))
        count = np.zeros_like(total)
        for (y, x), value in zip(windows, values):
            total[y:y + size, x:x + size] += value
            count[y:y + size, x:x + size] += 1
        assert count.min() > 0 and np.isfinite(values).all() and len(values) == len(windows)
        peak = windows[int(np.argmax(values))]
        maps[size] = (total / count, peak, values)
    return maps


def canvas(title):
    doc = Element('mxfile', host='Electron')
    diagram = SubElement(doc, 'diagram', id='public-cv', name=title)
    root = SubElement(SubElement(diagram, 'mxGraphModel', background='#ffffff', page='0'), 'root')
    SubElement(root, 'mxCell', id='0')
    SubElement(root, 'mxCell', id='1', parent='0')

    def cell(x, y, w, h, style, text=''):
        box = SubElement(root, 'mxCell', id=str(len(root)), value=text, style=style, vertex='1', parent='1')
        SubElement(box, 'mxGeometry', x=str(x), y=str(y), width=str(w), height=str(h), attrib={'as': 'geometry'})

    def label(x, y, w, text, fs=19, bold=False, align='center'):
        cell(x, y, w, 30, f'text;html=0;align={align};verticalAlign=middle;fontFamily=Arial;fontSize={fs};'
             f'fontStyle={int(bold)};fontColor=#000000;fillColor=none;strokeColor=none;', text)

    def picture(x, y, w, h, im):
        buf = BytesIO()
        im.save(buf, format='PNG')
        cell(x, y, w, h, 'shape=image;imageAspect=0;image=data:image/png,' + b64encode(buf.getvalue()).decode() + ';')

    return doc, label, picture


@torch.inference_mode()
def feature_energy(model, image):
    maps = []
    for name, layer in model.features.named_children():
        image = layer(image)
        if name in ('denseblock1', 'denseblock2', 'denseblock3', 'norm5'):
            centered = image - image.mean(dim=(2, 3), keepdim=True)
            maps.append(centered.square().mean(1).sqrt()[0].numpy())
    assert [m.shape for m in maps] == [(n, n) for n in (56, 28, 14, 7)]
    assert all(np.isfinite(m).all() for m in maps)
    return maps


def draw_feature_plate(out, cases):
    doc, label, picture = canvas('Public CXR DenseNet feature stages')
    cmap = mpl.colormaps['magma']
    width = 1224
    names = ('Model input', 'Dense block 1 · 56 × 56', 'Dense block 2 · 28 × 28',
             'Dense block 3 · 14 × 14', 'Final map · 7 × 7')
    for i, name in enumerate(names):
        label(i*250, 0, SIZE, name, fs=18, bold=True)
    stage_max = np.max([[m.max() for m in maps] for _, _, maps in cases], axis=0)
    assert (stage_max > 0).all()
    for i, (name, gray, maps) in enumerate(cases):
        y = 37 + i*266
        label(0, y, width, f'{chr(65+i)}   {name}', fs=22, bold=True, align='left')
        picture(0, y+32, SIZE, SIZE, Image.fromarray(np.uint8(np.round(gray * 255))))
        for j, (m, bound) in enumerate(zip(maps, stage_max), 1):
            repeats = SIZE // m.shape[0]
            expanded = np.repeat(np.repeat(m / bound, repeats, axis=0), repeats, axis=1)
            picture(j*250, y+32, SIZE, SIZE, overlay(gray, expanded, cmap, .75*expanded))
    label(0, 574, width, 'Brightness shows channel-centered activation energy · scales shared across images within each stage', fs=17)
    label(0, 602, width, 'Frank Gaillard / Radiopaedia (CC BY-SA 3.0) and James Heilman, MD (CC BY-SA 4.0) · Wikimedia Commons', fs=16)
    label(0, 628, width, 'Pulmonary_oedema.jpg and Effusion.png · resized with overlays · figure CC BY-SA 4.0', fs=16)
    ElementTree(doc).write(out / 'cv-feature-stages.drawio', encoding='utf-8', xml_declaration=True)


def draw_plate(out, cases):
    doc, label, picture = canvas('Public CXR spatial diagnostics')
    step = 250
    width = 4*step + SIZE
    cmap = mpl.colormaps['RdBu_r']
    occ_limit = np.ceil(10 * max(np.abs(m[0]).max() for _, _, _, maps in cases for m in maps.values())) / 10
    grid_limit = max(np.abs(grid).max() for _, _, grid, _ in cases)
    assert occ_limit > 0 and grid_limit > 0
    headers = ('Input (224 × 224)', '7 × 7 signed spatial map', 'Mask 32 × 32', 'Mask 48 × 48', 'Mask 64 × 64')
    for i, title in enumerate(headers):
        label(i*step, 0, SIZE, title, fs=20, bold=True)
    for idx, (name, gray, grid, maps) in enumerate(cases):
        top = 40 + 302*idx
        label(0, top, width, f'{chr(65+idx)}   {name}', fs=22, bold=True, align='left')
        y0 = top + 34
        picture(0, y0, SIZE, SIZE, Image.fromarray(np.uint8(np.round(gray * 255))))
        spatial = np.repeat(np.repeat(grid, 32, axis=0), 32, axis=1) / grid_limit
        picture(step, y0, SIZE, SIZE, overlay(gray, (spatial+1)/2, cmap, .72*np.abs(spatial)))
        for j, (size, (response, (y, x), drops)) in enumerate(maps.items(), 2):
            scale = response / occ_limit
            im = overlay(gray, (scale+1)/2, cmap, .72*np.abs(scale))
            marker = ImageDraw.Draw(im)
            bounds = (x, y, x+size-1, y+size-1)
            marker.rectangle(bounds, outline='black', width=3)
            marker.rectangle((x+1, y+1, x+size-2, y+size-2), outline='white', width=1)
            picture(j*step, y0, SIZE, SIZE, im)
            label(j*step, y0+SIZE+1, SIZE, f'Max drop {max(drops):+.2f}', fs=20)
    bar_y = 647
    values = np.linspace(0, 1, SIZE)
    gradient = Image.fromarray(np.uint8(np.round(cmap(values)[None, :, :3].repeat(12, axis=0)*255)))
    picture(step, bar_y, SIZE, 12, gradient)
    label(step, bar_y+12, SIZE, f'−{grid_limit:.2g}  |  0  |  +{grid_limit:.2g}')
    label(step, bar_y+38, SIZE, 'Relative contribution', fs=17)
    picture(2*step+95, bar_y, 2*SIZE, 12, gradient)
    label(2*step+95, bar_y+12, 2*SIZE, f'−{occ_limit:g}  |  0  |  +{occ_limit:g}')
    label(2*step+95, bar_y+38, 2*SIZE, 'Mean logit drop (red: falls, blue: rises)', fs=17)
    label(0, 726, width, 'Frank Gaillard / Radiopaedia (oedema, CC BY-SA 3.0) · James Heilman, MD (effusion, CC BY-SA 4.0)', fs=16)
    label(0, 752, width, 'Wikimedia Commons: Pulmonary_oedema.jpg and Effusion.png · Resized with overlays · Figure CC BY-SA 4.0', fs=16)
    ElementTree(doc).write(out / 'cv-spatial-diagnostics.drawio', encoding='utf-8', xml_declaration=True)


def draw_encoder_plate(out, names, cases):
    doc, label, picture = canvas('Matched public CXR occlusion across encoders')
    step, width = 248, 4*248 + SIZE
    assert len(names) == 4 and len(cases) == 2
    cmap = mpl.colormaps['RdBu_r']
    for column, name in enumerate(('Model input', *names)):
        label(column*step, 0, SIZE, name, fs=19, bold=True)
    for row, (finding, gray, responses) in enumerate(cases):
        assert len(responses) == len(names)
        top = 37 + row*280
        label(0, top, width, f'{chr(65+row)}   {finding}', fs=22, bold=True, align='left')
        y0 = top + 30
        picture(0, y0, SIZE, SIZE, Image.fromarray(np.uint8(np.round(gray * 255))))
        for column, (mean_drop, (y, x), drops) in enumerate(responses, 1):
            assert len(drops) == 144 and mean_drop.shape == (SIZE, SIZE)
            bound = np.abs(mean_drop).max()
            response = mean_drop / (bound or 1)
            im = overlay(gray, (response+1)/2, cmap, .75*np.abs(response))
            marker = ImageDraw.Draw(im)
            marker.rectangle((x, y, x+47, y+47), outline='black', width=3)
            marker.rectangle((x+1, y+1, x+46, y+46), outline='white', width=1)
            picture(column*step, y0, SIZE, SIZE, im)
    bar_width = 360
    bar_x = (width-bar_width)//2
    rgba = cmap(np.linspace(0, 1, bar_width))[None, :, :3].repeat(11, axis=0)
    picture(bar_x, 599, bar_width, 11, Image.fromarray(np.uint8(np.round(rgba*255))))
    for x, text in ((bar_x-50, '−1'), (bar_x+bar_width//2, '0'), (bar_x+bar_width+50, '+1')):
        label(x-22, 613 if text == '0' else 589, 44, text, fs=17)
    label(0, 645, width, 'Mean logit drop, scaled per panel · Blue: score rises · Red: score falls', fs=19)
    label(0, 675, width, '48 × 48 local-mean mask · Stride 16 · 144 windows · Outline: strongest tested window', fs=18)
    label(0, 706, width, 'Frank Gaillard / Radiopaedia (CC BY-SA 3.0) · James Heilman, MD (CC BY-SA 4.0) · Wikimedia Commons', fs=16)
    label(0, 733, width, 'Pulmonary_oedema.jpg and Effusion.png · Resized with overlays · Figure CC BY-SA 4.0', fs=16)
    ElementTree(doc).write(out / 'cv-encoder-occlusion.drawio', encoding='utf-8', xml_declaration=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('images', 'checkpoint', 'probe-weights'):
        cli.add_argument(f'--{key}', type=Path, required=True)
    cli.add_argument('--stages-only', action='store_true')
    args = cli.parse_args()
    out = ROOT / 'outputs' / 'extended-report' / 'paper-figures'
    previous = json.loads((out.parent / 'public-probe-comparison.json').read_text())
    assert sha256(args.checkpoint.read_bytes()).hexdigest() == previous['checkpoint_sha256']
    weights = np.load(args.probe_weights, allow_pickle=False)
    assert weights.shape == (2, 1024) and np.isfinite(weights).all()
    torch.set_num_threads(4)
    model = densenet121(num_classes=18)
    model.features.conv0 = nn.Conv2d(1, 64, 7, stride=2, padding=3, bias=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    model.eval().requires_grad_(False)
    result, summary, stages = [], [], []
    for case, w, ref in zip(CASES, weights, previous['cases']):
        name, filename, _, _, source, _, expected = case
        path = args.images / filename
        assert sha256(path.read_bytes()).hexdigest() == expected
        _, image, _ = load_image(path)
        gray = ((image[0, 0] + 1024) / 2048).numpy()
        stages.append((name, gray, feature_energy(model, image)))
        if args.stages_only:
            continue
        spatial, maps = diagnose(model, image, torch.from_numpy(w).double())
        old = ref['Group 23']
        np.testing.assert_allclose(max(maps[48][2]), old['max_drop'], atol=2e-4, rtol=0)
        assert list(maps[48][1]) == old['max_window_top_left_yx']
        result.append((name, gray, spatial, maps))
        summary.append(dict(finding=name, source=source, grid_abs_max=float(np.abs(spatial).max()),
                            masks=[dict(size=size, peak_center_yx=[int(v+size/2) for v in peak], max_logit_drop=max(drops),
                                        n_windows=len(drops)) for size, (_, peak, drops) in maps.items()]))
    draw_feature_plate(out, stages)
    if args.stages_only:
        print('Verified four DenseNet grids: 56, 28, 14 and 7 pixels per side.')
        return
    draw_plate(out, result)
    (out / 'cv-spatial-diagnostics.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('Both 48-pixel scans matched the archived comparisons; all three scales rendered.')


if __name__ == '__main__':
    main()
