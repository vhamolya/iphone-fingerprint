"""Is the shared pattern a product of the wavelet filter? The strangers test and line-ups with two other filters.

  wavelet    the paper's filter (fingerprint.py): Wiener shrinkage of db4 wavelet details
  wiener     an adaptive Wiener filter on the pixels (Lee's filter): F = μ + max(v − σ², 0) / max(v, σ²) · (I − μ),
             with the local mean μ and variance v in a 5 × 5 window and σ = 5. It uses no wavelets.
  gaussian   no adaptation at all: F is the photo blurred with a Gaussian of 1 pixel, so W is a plain high-pass

Each residual loses its row and column means, as in fingerprint.noise, and the clean-up and the score are unchanged.

  strangers  the strangers test of strangers_all.py on every model, each filter on the same photos. The groups are
             drawn again from the photos on disk, so the wavelet row is close to strangers_all.csv, not equal to it.
  lineups    the line-ups of lineups.py (same phones, same photos) for MODELS, plain score only; the metrics are
             those of evaluate.py.

Run: uv run --group paper paper/analysis/denoisers.py [strangers] [lineups]
Writes paper/analysis/results/denoisers_strangers.csv and denoisers_lineups.csv (numbers only).
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import fft as sfft
from scipy.ndimage import gaussian_filter, uniform_filter

sys.argv.append('--offline')           # only photos that the earlier runs downloaded

from common import DATA, RESULTS, SENSOR, WORK, fp, strict_originals  # noqa: E402
from evaluate import SEED as EVAL_SEED, evaluate  # noqa: E402
from lineups import SEED, pce_fast, plan as lineup_plan  # noqa: E402
from strangers_all import plan as strangers_plan  # noqa: E402

MODELS = ['iPhone 13', 'iPhone 15', 'iPhone 16', 'iPhone 17 Pro']
OUT = WORK / 'denoisers'


def _less_means(w):
    return (w - w.mean(1, keepdims=True) - w.mean(0, keepdims=True)).astype(np.float32)


def wiener(photo, sigma=fp.SIGMA, window=5):
    mean = uniform_filter(photo, window)
    var = np.maximum(uniform_filter(photo * photo, window) - mean * mean, 0)
    gain = np.maximum(var - sigma ** 2, 0) / np.maximum(var, sigma ** 2)
    return _less_means((photo - mean) * (1 - gain))            # I − F


def gaussian(photo):
    return _less_means(photo - gaussian_filter(photo, 1.0))


FILTERS = dict(wavelet=fp.noise, wiener=wiener, gaussian=gaussian)


def _sums(args):
    """Σ W·I for each filter and Σ I² over a chunk of photos."""
    paths, shape = args
    top = {f: np.zeros(shape, np.float64) for f in FILTERS}
    bottom = np.zeros(shape, np.float64)
    used = 0
    for p in paths:
        try:
            photo = fp.load(DATA / p)
        except Exception:
            continue
        if photo.shape != shape:
            continue
        for f, noise in FILTERS.items():
            top[f] += noise(photo) * photo
        bottom += photo * photo
        used += 1
    return {f: t.astype(np.float32) for f, t in top.items()}, bottom.astype(np.float32), used


def sums(paths, shape, pool, chunk=4):
    paths = list(paths)
    top, bottom, used = {f: 0 for f in FILTERS}, 0, 0
    for t, b, u in pool.map(_sums, [(paths[i:i + chunk], shape) for i in range(0, len(paths), chunk)]):
        top = {f: top[f] + t[f].astype(np.float64) for f in FILTERS}
        bottom, used = bottom + b.astype(np.float64), used + u
    return top, bottom, used


def strangers(pool):
    cells = strangers_plan(strict_originals())
    rows = []
    for model in dict.fromkeys(c['model'] for c in cells):
        mine = [c for c in cells if c['model'] == model]
        shape = SENSOR[mine[0]['mp']]
        # A photo is filtered once: photos that fall on the same side in every split are summed together.
        side = {}
        for c in mine:
            for half in 'ab':
                for p in c[half]:
                    side[p] = side.get(p, '') + half
        atoms = {}
        for key in set(side.values()):
            atoms[key] = sums([p for p, k in side.items() if k == key], shape, pool)
        for i, c in enumerate(mine):
            row = dict(model=model, megapixels=c['mp'], split=c['split'])
            for f in FILTERS:
                ks = []
                for half in 'ab':
                    parts = [a for key, a in atoms.items() if key[i] == half]
                    k = sum(a[0][f] for a in parts) / (sum(a[1] for a in parts) + 1)
                    ks.append(fp.clean_up(k.astype(np.float32)))
                    row[f'photos_{half}'] = sum(a[2] for a in parts)
                row[f] = round(fp.pce(*ks), 1)
            rows.append(row)
            print(row, flush=True)
            pd.DataFrame(rows).to_csv(RESULTS / 'denoisers_strangers.csv', index=False)
    table = pd.DataFrame(rows).groupby('model', sort=False)[list(FILTERS)].median().round(1)
    print('\n' + table.to_string())


def _score(args):
    path, tag, n = args
    try:
        photo = fp.load(DATA / path)
    except Exception:
        return None
    out = {}
    for f, noise in FILTERS.items():
        ks = [np.load(OUT / f'{tag}_{f}_{j}.npy', mmap_mode='r') for j in range(n)]
        if photo.shape != ks[0].shape:
            return None
        w = fp.zero_mean(noise(photo))
        fw = sfft.rfft2(w - w.mean(), workers=1)
        out[f] = [pce_fast(w, photo * np.asarray(k), fw) for k in ks]
    return out


def lineups(pool):
    s = strict_originals()
    done = RESULTS / 'denoisers_lineups.csv'       # an interrupted run continues after its finished models
    rows = pd.read_csv(done).to_dict('records') if done.exists() else []
    for model in MODELS:
        if any(r['model'] == model for r in rows):
            continue
        mp, phones, _ = lineup_plan(s, model, np.random.default_rng([SEED, sum(map(ord, model))]))
        shape, tag = SENSOR[mp], model.replace(' ', '_')
        for j, ph in enumerate(phones):
            top, bottom, _ = sums(ph['fp'], shape, pool, chunk=1)
            for f in FILTERS:
                np.save(OUT / f'{tag}_{f}_{j}.npy', fp.clean_up((top[f] / (bottom + 1)).astype(np.float32)))
        jobs = [(p, tag, len(phones)) for ph in phones for p in ph['test']]
        owners = [j for j, ph in enumerate(phones) for _ in ph['test']]
        scores = {f: [] for f in FILTERS}
        test = 0
        for true, result in zip(owners, pool.map(_score, jobs)):
            if result is None:
                continue
            for f in FILTERS:
                scores[f] += [dict(test=test, true=true, candidate=j, plain=v, removed=v)
                              for j, v in enumerate(result[f])]
            test += 1
        for f in FILTERS:
            r = evaluate(model, pd.DataFrame(scores[f]), np.random.default_rng([EVAL_SEED, sum(map(ord, model))]))
            rows.append(dict(model=model, filter=f, **{k: r[k] for k in (
                'phones', 'test_photos', 'rank1_plain1', 'rank1_plain5', 'far60_plain', 'tpr60_plain', 'tpr5_plain',
                'auc_plain', 'rank1_znorm1', 'rank1_znorm5')}))
            print(rows[-1], flush=True)
        for path in OUT.glob(f'{tag}_*.npy'):
            path.unlink()
        pd.DataFrame(rows).round(4).to_csv(RESULTS / 'denoisers_lineups.csv', index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    todo = [a for a in sys.argv[1:] if a in ('strangers', 'lineups')] or ['strangers', 'lineups']
    with ProcessPoolExecutor(12) as pool:
        for name in todo:
            {'strangers': strangers, 'lineups': lineups}[name](pool)
