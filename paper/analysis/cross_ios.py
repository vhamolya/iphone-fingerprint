"""Is the shared pattern the same on every iOS version of a model?

  ours     The groups of strangers of strangers_by_ios.py (first split) for the iPhone 16 family, which has cells on
           iOS 18 and on iOS 26: the PCE between two groups on the same iOS version and between groups on different
           versions. The photos are those already downloaded for strangers_by_ios.py.
  loison   The nine iPhone 17 Pro Max phones of Loison et al. (iOS 26.0.1, 26.1, 26.2): one cleaned fingerprint per
           phone from 20 photos, and the PCE between every pair of phones, within and across iOS versions.

If the pattern is one fixed pattern, pairs across versions score like pairs within a version.

Run: uv run --with pandas --with pyarrow paper/analysis/cross_ios.py [ours] [loison]
Writes paper/analysis/results/cross_ios.csv (numbers only).
"""
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from common import RESULTS, SENSOR, WORK, fingerprint, fp, strict_originals
from lineups import pce_fast
from loison import LOISON
from strangers_by_ios import plan

MODELS = ['iPhone 16', 'iPhone 16 Pro', 'iPhone 16 Pro Max', 'iPhone 16e']
SHAPE = SENSOR[24]
OUT = WORK / 'cross_ios'


def _pair(args):
    return pce_fast(np.load(args[0]), np.load(args[1]))


def ours(pool):
    cells = [c for c in plan(strict_originals()) if c['model'] in MODELS and c['split'] == 0]
    files = {}
    for c in cells:
        for half in 'ab':
            k, n = fingerprint(c[half], SHAPE, pool)
            files[c['model'], c['ios'], half] = OUT / f"{c['model'].replace(' ', '_')}_{c['ios']}_{half}.npy"
            np.save(files[c['model'], c['ios'], half], fp.clean_up(k))
            print(f"{c['model']} iOS {c['ios']} group {half}: {n} photos", flush=True)
    pairs = [(a, b) for a, b in itertools.combinations(files, 2) if a[0] == b[0]]
    rows = []
    for (a, b), v in zip(pairs, pool.map(_pair, [(files[a], files[b]) for a, b in pairs])):
        rows.append(dict(data='ours', model=a[0], a=f'iOS {a[1]}', b=f'iOS {b[1]}',
                         kind='same iOS version' if a[1] == b[1] else 'different iOS versions', pce=round(v, 1)))
    return rows


def _phone(args):
    paths, out = args
    top = np.zeros(SHAPE, np.float64)
    bottom = np.zeros(SHAPE, np.float64)
    for p in paths:
        photo = np.asarray(Image.open(p).convert('L'), np.float32)
        top += fp.noise(photo) * photo
        bottom += photo * photo
    np.save(out, fp.clean_up((top / (bottom + 1)).astype(np.float32)))


def loison(pool):
    rng = np.random.default_rng(2027)
    files = {}
    jobs = []
    for folder in sorted(LOISON.glob('*/*')):
        photos = [p for p in sorted(folder.glob('*.jpg')) if Image.open(p).size == (SHAPE[1], SHAPE[0])]
        if len(photos) < 20:
            continue
        files[folder.parent.name, folder.name] = OUT / f'loison_{folder.name}.npy'
        jobs.append(([photos[i] for i in rng.permutation(len(photos))[:20]], files[folder.parent.name, folder.name]))
    list(pool.map(_phone, jobs))
    pairs = list(itertools.combinations(files, 2))
    rows = []
    for (a, b), v in zip(pairs, pool.map(_pair, [(files[a], files[b]) for a, b in pairs])):
        rows.append(dict(data='loison', model='iPhone 17 Pro Max', a=f'iOS {a[0]}', b=f'iOS {b[0]}',
                         kind='same iOS version' if a[0] == b[0] else 'different iOS versions', pce=round(v, 1)))
    return rows


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    todo = [a for a in sys.argv[1:] if a in ('ours', 'loison')] or ['ours', 'loison']
    rows = []
    with ProcessPoolExecutor(10) as pool:
        for name in todo:
            rows += {'ours': ours, 'loison': loison}[name](pool)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / 'cross_ios.csv', index=False)
    print(out.groupby(['data', 'model', 'a', 'b']).pce.agg(['size', 'min', 'median', 'max']).round(0).to_string())
    print(out.groupby(['data', 'kind']).pce.agg(['size', 'min', 'median', 'max']).round(0).to_string())
