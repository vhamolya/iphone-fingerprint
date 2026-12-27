"""The provenance check of authenticity.py with the pattern of the large pool.

authenticity.py scores one image against P, the mean of nine models' patterns from about 100 strangers each. Here P
is the cleaned fingerprint of the pool of big_pool.py (photos of ten models, none by a photographer of a line-up
phone). For a genuine photo, P again leaves out the photos of the photo's own model. The images are those of
authenticity.py, so the two patterns are compared on the same images; the forged images are left out, since they
were made to match the other pattern.

Run: uv run --group paper paper/analysis/authenticity_pool.py      (after big_pool.py and authenticity.py)
Writes paper/analysis/results/authenticity_pool.csv and localization_pool.csv (numbers only).
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.argv.append('--offline')           # only photos that the earlier runs downloaded

from authenticity import SHAPE, THRESHOLDS, _block_map, _score, flux_sets, real_sets  # noqa: E402
from big_pool import MODELS, pool_photos  # noqa: E402
from common import RESULTS, WORK, _partial, fp, strict_originals  # noqa: E402
from evaluate import auc  # noqa: E402

OUT = WORK / 'authenticity_pool'


def sums(t: pd.DataFrame, pool) -> dict:
    """Σ W·I and Σ I² of the pool's photos, per model, so that a model can be left out."""
    out = {}
    for model in MODELS:
        file = OUT / f"sums_{model.replace(' ', '_')}.npz"
        if not file.exists():
            paths = list(t.file_path[t.phone == model])
            top = bottom = 0
            used = 0
            for a, b, u in pool.map(_partial, [(paths[i:i + 10], SHAPE) for i in range(0, len(paths), 10)]):
                top, bottom, used = top + a, bottom + b, used + u
            np.savez(file, top=top, bottom=bottom, used=used)
            print(f'{model}: {used} photos', flush=True)
        out[model] = np.load(file)
    return out


def main():
    OUT.mkdir(exist_ok=True)
    s = strict_originals()
    _, t = pool_photos(s)
    with ProcessPoolExecutor(12) as pool:
        parts = sums(t, pool)
        patterns, used = {}, {}
        for leave_out in [None] + MODELS:
            keep = [m for m in MODELS if m != leave_out]
            k = sum(parts[m]['top'] for m in keep) / (sum(parts[m]['bottom'] for m in keep) + 1)
            patterns[leave_out] = OUT / f"pattern_{(leave_out or 'all').replace(' ', '_')}.npy"
            used[leave_out] = int(sum(parts[m]['used'] for m in keep))
            np.save(patterns[leave_out], fp.clean_up(k.astype(np.float32)))
        print('photos behind each pattern:', {k or 'all': v for k, v in used.items()}, flush=True)
        rows = real_sets(s) + [r for r in flux_sets() if r[0] != 'flux-forged']
        scores = list(pool.map(_score, [(p, patterns[m if kind == 'real-16+' else None]) for kind, m, p in rows],
                               chunksize=2))
        new = pd.DataFrame([dict(set=k, model=m, path=str(p), pce=v) for (k, m, p), v in zip(rows, scores)
                            if v is not None])
        new.to_csv(OUT / 'scores.csv', index=False)                 # private: has file names
        old = pd.read_csv(WORK / 'authenticity_scores.csv')
        old = old[old.path.isin(new.path) & old.set.isin(new.set.unique())]
        table = []
        for label, d in (('nine patterns of about 100 photos', old), (f'pool of {used[None]} photos', new)):
            real = d.pce[d.set == 'real-16+'].to_numpy()
            for name, g in d.groupby('set', sort=False):
                x = g.pce.to_numpy()
                table.append(dict(pattern=label, set=name, images=len(x), median=np.median(x),
                                  q05=np.quantile(x, 0.05), q95=np.quantile(x, 0.95), min=x.min(), max=x.max(),
                                  **{f'above{v}': (x > v).mean() for v in THRESHOLDS},
                                  auc_vs_real16=np.nan if name == 'real-16+' else auc(real, x)))
        table = pd.DataFrame(table).round(3)
        table.to_csv(RESULTS / 'authenticity_pool.csv', index=False)
        print(table.to_string(index=False), flush=True)
        # the block map of local edits, as authenticity.localize, with the pool's pattern
        masks, loc = WORK / 'flux' / 'masks', []
        for kind in ('edit-local', 'resave'):
            files = sorted((WORK / 'flux' / kind).glob('*.jpg'))
            jobs = [(f, masks / f'{f.stem}.png', patterns[None]) for f in files]
            for f, r in zip(files, pool.map(_block_map, jobs)):
                if r is None:
                    continue
                rho, inside = r
                a, b = rho[inside > 0.5], rho[inside < 0.05]
                if len(a) >= 5 and len(b) >= 5:
                    loc.append(dict(set=kind, auc=auc(-a, -b), rho_inside=float(np.median(a)),
                                    rho_outside=float(np.median(b))))
        if loc:
            loc = pd.DataFrame(loc).groupby('set').agg(images=('auc', 'size'), median_auc=('auc', 'median'),
                                                       rho_inside=('rho_inside', 'median'),
                                                       rho_outside=('rho_outside', 'median')).round(4)
            loc.to_csv(RESULTS / 'localization_pool.csv')
            print(loc.to_string())


if __name__ == '__main__':
    main()
