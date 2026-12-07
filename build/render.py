#!/usr/bin/env python3
"""Render logo_1.jpg as minimal gradient ASCII art (animated SVG).

The source is a 58x58 pixel-art avatar. This script:

  1. recovers the art pixels by median-sampling a grid over the JPEG and finds
     the flat background colour, so the figure can be masked cleanly
  2. ranks the luminance of the figure's pixels and maps that rank onto a short
     glyph ramp — the art has only a handful of distinct tones, so an affine
     map onto the ramp would collapse to two glyphs
  3. adds ordered (Bayer 4x4) dithering so each flat colour area becomes a
     stable glyph texture instead of a single repeated character
  4. paints the whole block with one `userSpaceOnUse` linear gradient, which
     keeps the file at a few KB and gives the minimal look
  5. emits one <text> per row, each with a staggered CSS animation, so the art
     types itself out top-to-bottom. The header comment keeps the stylesheet
     inside the file, which is what makes the animation work under
     <img src="..."> in a README.

Run:  python3 build/render.py            # writes assets/ascii-art.svg
      python3 build/render.py --static   # no animation (for inspection)
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'logo_1.jpg'
OUT = ROOT / 'assets' / 'ascii-art.svg'

FONT_CANDIDATES = [
    '/usr/share/fonts/noto/NotoSansMono-Bold.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
]
GRID = 58          # the avatar is a 58x58 pixel-art render
RAMP = '.:-=+*%#@'  # 9 steps: enough tone, still reads as minimal

BG_THRESHOLD = 40  # colour distance from the flat background that counts as figure
CELL_W, CELL_H = 0.6, 1.0   # monospace advance / line height, in em

BAYER4 = np.array([[0, 8, 2, 10],
                   [12, 4, 14, 6],
                   [3, 11, 1, 9],
                   [15, 7, 13, 5]], np.float32) / 16.0


def pixel_grid(grid=GRID):
    """Median-sample the JPEG back onto the art grid, then crop to the figure."""
    im = Image.open(SRC).convert('RGB')
    w, h = im.size
    a = np.array(im).astype(np.float32)

    # the background is one flat colour and dominates the frame
    q = (a // 8).astype(int).reshape(-1, 3)
    key = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    bg = a.reshape(-1, 3)[key == np.bincount(key).argmax()].mean(0)

    out = np.zeros((grid, grid, 3), np.float32)
    for j in range(grid):
        y0, y1 = int(j * h / grid), max(int((j + 1) * h / grid), int(j * h / grid) + 1)
        for i in range(grid):
            x0, x1 = int(i * w / grid), max(int((i + 1) * w / grid), int(i * w / grid) + 1)
            # art pixels are flat, so the median recovers them despite JPEG noise
            out[j, i] = np.median(a[y0:y1, x0:x1].reshape(-1, 3), axis=0)

    dist = np.sqrt(((out - bg) ** 2).sum(2))
    ys, xs = np.nonzero(dist > BG_THRESHOLD)
    y0, y1 = max(int(ys.min()) - 1, 0), int(ys.max()) + 2
    x0, x1 = max(int(xs.min()) - 1, 0), int(xs.max()) + 2
    return out[y0:y1, x0:x1], dist[y0:y1, x0:x1]


def measure_ramp(ramp):
    """Ink coverage of each glyph inside one character cell, from the real font."""
    font_path = next((p for p in FONT_CANDIDATES if Path(p).exists()), None)
    fs = 120
    font = ImageFont.truetype(font_path, fs) if font_path else ImageFont.load_default()
    adv, hgt = int(CELL_W * fs), int(CELL_H * fs)
    canvas = Image.new('L', (adv * len(ramp), hgt), 0)
    ImageDraw.Draw(canvas).text((0, 0), ramp, fill=255, font=font)
    a = np.array(canvas)
    return [float((a[:, i * adv:(i + 1) * adv] > 60).mean()) for i in range(len(ramp))]


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def build(out=OUT, cell=11.0, animate=True, gamma=1.3, dither=0.35,
          canvas='#080b14', g_from='#6ee7ff', g_to='#b48cff',
          fill_in=2.2, row_ms=45):
    pix, dist = pixel_grid()
    mask = dist > BG_THRESHOLD
    lum = (0.299 * pix[:, :, 0] + 0.587 * pix[:, :, 1] + 0.114 * pix[:, :, 2]) / 255.0
    gh, gw = dist.shape

    cov = measure_ramp(RAMP)
    order = sorted(range(len(cov)), key=lambda i: cov[i])
    covs = np.array([cov[i] for i in order])
    chars = [RAMP[i] for i in order]

    # darker pixel -> denser glyph; rank-equalise so the whole ramp gets used
    sel = lum[mask]
    rank = np.zeros(mask.shape, np.float32)
    rank[mask] = np.argsort(np.argsort(sel)).astype(np.float32) / max(len(sel) - 1, 1)
    tone = (1.0 - rank) ** gamma
    yy, xx = np.mgrid[0:gh, 0:gw]
    tone = np.clip(tone + (BAYER4[yy % 4, xx % 4] - 0.5) * dither / len(chars) * 2, 0, 1)

    # land the ink target inside the ramp's measured coverage range
    ink = covs[0] + (covs[-1] - covs[0]) * tone
    idx = np.abs(ink[..., None] - covs[None, None, :]).argmin(2)

    w, h = gw * cell, gh * cell
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" '
        f'width="{w:.0f}" height="{h:.0f}" '
        f'font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,monospace">'
    ]
    if animate:
        parts.append('<style><![CDATA[')
        parts.append('text{white-space:pre}')
        # baseline opacity stays 1, so a renderer that ignores CSS still shows the
        # art; the animation supplies the hidden start state itself
        parts.append('@keyframes in{from{opacity:0;transform:translateY(-3px)}'
                     'to{opacity:1;transform:none}}')
        parts.append('.r{animation:in .5s ease-out both}')
        for j in range(gh):
            parts.append(f'.r{j}{{animation-delay:{j * row_ms:.0f}ms}}')
        parts.append(']]></style>')
    parts.append(
        '<defs><linearGradient id="g" gradientUnits="userSpaceOnUse" '
        f'x1="0" y1="0" x2="0" y2="{h:.0f}">'
        f'<stop offset="0" stop-color="{g_from}"/>'
        f'<stop offset="1" stop-color="{g_to}"/></linearGradient></defs>')
    parts.append(f'<rect width="{w:.0f}" height="{h:.0f}" fill="{canvas}"/>')
    base = cell * 0.80
    for j in range(gh):
        line = ''.join(chars[idx[j, i]] if mask[j, i] else ' ' for i in range(gw)).rstrip()
        if not line:
            continue
        cls = f' class="r r{j}"' if animate else ''
        parts.append(f'<text x="0" y="{j * cell + base:.2f}" font-size="{cell:.2f}" '
                     f'fill="url(#g)" xml:space="preserve"{cls}>{esc(line)}</text>')
    parts.append('</svg>')

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    svg = '\n'.join(parts)
    out.write_text(svg, encoding='utf-8')
    print(f'{out}  {len(svg.encode()) / 1024:.1f} KB  {gw}x{gh} chars  '
          f'{w:.0f}x{h:.0f} px')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--cell', type=float, default=11.0)
    ap.add_argument('--gamma', type=float, default=1.3)
    ap.add_argument('--dither', type=float, default=0.35)
    ap.add_argument('--from', dest='g_from', default='#6ee7ff')
    ap.add_argument('--to', dest='g_to', default='#b48cff')
    ap.add_argument('--canvas', default='#080b14')
    ap.add_argument('--static', action='store_true')
    a = ap.parse_args()
    build(a.out, a.cell, not a.static, a.gamma, a.dither, a.canvas, a.g_from, a.g_to)
