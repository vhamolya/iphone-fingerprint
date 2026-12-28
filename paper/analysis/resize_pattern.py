"""Why do resized copies of recent iPhones give fewer false matches? The strangers test on resized photos.

For two recent models, the two groups of strangers of strangers_all.py (first split) are scored four ways:

  resized first    every photo is resized as in resave.py (Lanczos, JPEG quality 95) before its residual is taken,
                   and the two groups' cleaned fingerprints are compared: how much shared pattern do resized
                   photos carry?
  resized after    the two full-size cleaned fingerprints are resized by the same factor and compared: how much of
                   the full-size pattern lies at the scales that the smaller frame keeps?

Run: uv run --group paper paper/analysis/resize_pattern.py --offline
Writes paper/analysis/results/resize_pattern.csv (numbers only).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from common import RESULTS, SENSOR, fp, strict_originals
from resave import VARIANTS, copy_of
from strangers_all import plan

MODELS = ['iPhone 16', 'iPhone 17 Pro']
SIZES = ['original', 'resize-70', 'resize-50', 'resize-30']


def _sums(args):
    paths, variant, shape = args
    top = bottom = 0
    used = 0
    for p in paths:
        photo = copy_of(p, variant, shape)
        if photo is None:
            continue
        top = top + fp.noise(photo).astype(np.float64) * photo
        bottom = bottom + photo.astype(np.float64) ** 2
        used += 1
    return top, bottom, used


def fingerprint(paths, variant, shape, pool):
    top = bottom = 0
    used = 0
    for a, b, u in pool.map(_sums, [(paths[i:i + 4], variant, shape) for i in range(0, len(paths), 4)]):
        top, bottom, used = top + a, bottom + b, used + u
    return top / (bottom + 1), used


def shrink(k: np.ndarray, scale: float) -> np.ndarray:
    size = (round(k.shape[1] * scale), round(k.shape[0] * scale))
    return np.asarray(Image.fromarray(k.astype(np.float32), mode='F').resize(size, Image.LANCZOS), np.float32)


def main():
    cells = [c for c in plan(strict_originals()) if c['model'] in MODELS and c['split'] == 0]
    rows = []
    with ProcessPoolExecutor(12) as pool:
        for c in cells:
            shape = SENSOR[c['mp']]
            full = {}
            for variant in SIZES:
                (ka, na), (kb, nb) = (fingerprint(c[h], variant, shape, pool) for h in 'ab')
                row = dict(model=c['model'], variant=variant, photos_a=na, photos_b=nb,
                           resized_first=round(fp.pce(fp.clean_up(ka.astype(np.float32)),
                                                      fp.clean_up(kb.astype(np.float32))), 1))
                if variant == 'original':
                    full = dict(a=ka, b=kb)
                else:
                    scale = VARIANTS[variant]['scale']
                    row['resized_after'] = round(fp.pce(fp.clean_up(shrink(full['a'], scale)),
                                                        fp.clean_up(shrink(full['b'], scale))), 1)
                rows.append(row)
                print(row, flush=True)
                pd.DataFrame(rows).to_csv(RESULTS / 'resize_pattern.csv', index=False)


if __name__ == '__main__':
    main()
