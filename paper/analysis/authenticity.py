"""Does one photo carry the iPhone 16-and-later processing pattern? A check on where a photo came from.

The strangers' patterns of the iPhone 16 and 17 families match one another (PCE in the thousands), so one pooled
pattern P stands for the whole generation. Each image is scored once, PCE(W, I·P), at the 24 MP frame size:

  real-16+     held-out test photos of lineups.py (never in a strangers' pool); P leaves out the photo's own model
  real-15      iPhone 15 family originals: the same frame size, from before the pattern
  flux-*       FLUX 3 Image Klein images from flux_make.py, one folder per set under WORK/flux/

Run after lineups.py:  uv run --with pandas --with pyarrow paper/analysis/authenticity.py
Writes paper/analysis/results/authenticity.csv (numbers only) and WORK/authenticity_scores.csv (private).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import DATA, RESULTS, SENSOR, WORK, fp, strict_originals
from evaluate import auc
from lineups import pce_fast, plan, SEED

NEW = ['iPhone 16', 'iPhone 16 Pro', 'iPhone 16 Pro Max', 'iPhone 16e', 'iPhone 17', 'iPhone 17 Pro',
       'iPhone 17 Pro Max', 'iPhone Air', 'iPhone 17e']
OLD = ['iPhone 15', 'iPhone 15 Plus', 'iPhone 15 Pro', 'iPhone 15 Pro Max']
SHAPE = SENSOR[24]
PER_OLD_MODEL = 40
THRESHOLDS = (60, 200, 500, 1000)


def pooled(exclude: str | None = None) -> np.ndarray:
    """Mean of the models' cleaned strangers' patterns, each scaled to unit norm."""
    total = np.zeros(SHAPE, np.float64)
    for m in NEW:
        if m == exclude:
            continue
        s = np.load(WORK / 'lineups' / m.replace(' ', '_') / 's.npy').astype(np.float64)
        total += s / np.linalg.norm(s)
    return total.astype(np.float32)


def _score(args):
    path, pattern_file = args
    try:
        photo = fp.load(path)
    except Exception:
        return None
    if photo.shape != SHAPE:
        return None
    w = fp.zero_mean(fp.noise(photo))
    return pce_fast(w, photo * np.load(pattern_file, mmap_mode='r'))


def real_sets(s: pd.DataFrame):
    """(set, model, path) for real photos already on disk."""
    rows = []
    for m in NEW:
        _, phones, _ = plan(s, m, np.random.default_rng([SEED, sum(map(ord, m))]))
        rows += [('real-16+', m, DATA / p) for ph in phones for p in ph['test'] if (DATA / p).exists()]
    rng = np.random.default_rng(SEED)
    old = s[s.phone.isin(OLD) & (s.mp == 24)]
    for m, g in old.groupby('phone'):
        on_disk = [p for p in g.file_path if (DATA / p).exists()]
        for p in rng.permutation(on_disk)[:PER_OLD_MODEL]:
            rows.append(('real-15', m, DATA / p))
    return rows


def flux_sets():
    rows = []
    for folder in sorted((WORK / 'flux').glob('*/')):
        rows += [(f'flux-{folder.name}', '', p) for p in sorted(folder.glob('*.jpg'))]
    return rows


def main():
    s = strict_originals()
    patterns = {None: WORK / 'pattern_pool.npy'}
    np.save(patterns[None], pooled())
    for m in NEW:
        patterns[m] = WORK / f'pattern_pool_without_{m.replace(" ", "_")}.npy'
        np.save(patterns[m], pooled(m))
    rows = real_sets(s) + flux_sets()
    jobs = [(p, patterns[m] if kind == 'real-16+' else patterns[None]) for kind, m, p in rows]
    with ProcessPoolExecutor(8) as pool:
        scores = list(pool.map(_score, jobs, chunksize=2))
    out = pd.DataFrame([dict(set=k, model=m, path=str(p), pce=v) for (k, m, p), v in zip(rows, scores)
                        if v is not None])
    out.to_csv(WORK / 'authenticity_scores.csv', index=False)        # private: has file names
    real = out.pce[out.set == 'real-16+'].to_numpy()
    table = []
    for name, g in out.groupby('set', sort=False):
        x = g.pce.to_numpy()
        table.append(dict(set=name, images=len(x), median=np.median(x), q05=np.quantile(x, 0.05),
                          q95=np.quantile(x, 0.95), **{f'above{t}': (x > t).mean() for t in THRESHOLDS},
                          auc_vs_real16=np.nan if name == 'real-16+' else auc(real, x)))
    table = pd.DataFrame(table).round(3)
    table.to_csv(RESULTS / 'authenticity.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
