"""Copies on one side only: the fingerprint comes from originals and only the questioned photo is a copy.

resave.py passes the fingerprint photos and the test photo through the same operation. An examiner who holds the
phone has its originals, and only the questioned photo is a copy. Here the fingerprints are those of lineups.py
(five originals each); the test photo goes through a variant of resave.py, and for a resized copy the fingerprint
is resized to the copy's size (Lanczos) before scoring. The line-ups are those of resave.py.

Run after lineups.py:  uv run --group paper paper/analysis/copies_one_sided.py "iPhone 13" ... --offline
Writes paper/analysis/results/copies_one_sided.csv (numbers only); appends to it model by model.
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy import fft as sfft

from common import RESULTS, SENSOR, WORK, fp, strict_originals
from lineups import SEED, pce_fast, plan
from resave import copy_of, rank1

VARIANTS = ['original', 'resize-70', 'resize-50', 'jpeg-70', 'messenger']


def _score(args):
    path, variant, shape, files = args
    photo = copy_of(path, variant, shape)
    if photo is None:
        return None
    w = fp.zero_mean(fp.noise(photo))
    fw = sfft.rfft2(w - w.mean(), workers=1)
    out = []
    for f in files:
        k = np.load(f)
        if k.shape != photo.shape:
            k = np.asarray(Image.fromarray(k, mode='F').resize(photo.shape[::-1], Image.LANCZOS), np.float32)
        out.append(pce_fast(w, photo * k, fw))
    return out


def run(model: str, pool, rows):
    s = strict_originals()
    mp, phones, _ = plan(s, model, np.random.default_rng([SEED, sum(map(ord, model))]))
    kdir = WORK / 'lineups' / model.replace(' ', '_')
    keep = [j for j in range(len(phones)) if (kdir / f'k{j}.npy').exists() and np.load(kdir / f'k{j}.npy').any()]
    files = [kdir / f'k{j}.npy' for j in keep]
    for variant in VARIANTS:
        jobs = [(p, variant, SENSOR[mp], files) for j in keep for p in phones[j]['test']]
        true = np.array([i for i, j in enumerate(keep) for _ in phones[j]['test']])
        got = list(pool.map(_score, jobs))
        ok = [i for i, g in enumerate(got) if g is not None]
        scores, t = np.array([got[i] for i in ok]), true[ok]
        one, five = rank1(scores, t, np.random.default_rng([SEED, sum(map(ord, model))]))
        other = scores[t[:, None] != np.arange(scores.shape[1])[None, :]]
        rows.append(dict(model=model, variant=variant, phones=len(keep), test_photos=len(ok),
                         rank1_one=round(one, 4), rank1_five=round(five, 4),
                         far60=round(float((other > 60).mean()), 4)))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / 'copies_one_sided.csv', index=False)


if __name__ == '__main__':
    out = RESULTS / 'copies_one_sided.csv'
    names = [a for a in sys.argv[1:] if not a.startswith('--')]
    rows = pd.read_csv(out).to_dict('records') if out.exists() else []
    rows = [r for r in rows if r['model'] not in names]
    with ProcessPoolExecutor(12) as pool:
        for name in names:
            run(name, pool, rows)
