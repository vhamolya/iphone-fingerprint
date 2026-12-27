"""Our pipeline on the iPhone 17 Pro Max photos of Loison et al. (2026), under their protocol and variations of it.

Their data: 10 Flickr users in three iOS versions (26.0.1: 2, 26.1: 4, 26.2: 4), 40 photos each, listed in
github.com/Benjamin-Loison/PRNU_New_Hope (dataset/flickr.json) and downloaded to LOISON with their script.
Their protocol: 20 reference photos per phone, stored in sensor order; the other 20 are test photos; ΔsPCE subtracts
the mean score against the other phones of the same iOS version; a test photo is scored as stored and turned by
180°, and the higher score counts; green channel, 5 × 5 peak window. In their code (ipol.im/pub/pre/662) the row
and column means are removed from each noise residual, and the fingerprint gets no further clean-up.

One 26.0.1 user no longer offers originals, so we have 9 phones and that version has no cohort.
We cannot repeat their random split (GNU shuf with a fixed source), so we draw our own, SPLITS times.

Settings compared, each against the first:
  ours-20    20 reference photos, our luminance pipeline and clean-up, cohort = same iOS version
  ours-10, ours-5     the first 10 or 5 of the same reference photos
  theirs-20  20 reference photos and their code's order of operations (ipol.im/pub/pre/662): green channel, the row
             and column means removed from each noise residual, no clean-up of the fingerprint, 5 × 5 window
  theirs-20-zm   the same, with the fingerprint and the test residual zero-meaned on the four 2 × 2 sub-lattices
and for each, ΔsPCE with the cohort of the same iOS version or of all nine other phones, and the per-fingerprint
normalisation of evaluate.py, alone and followed by the ΔsPCE step (cohort of the same version).

Run: uv run --group paper paper/analysis/loison.py [--metrics-only]
  --metrics-only recomputes the table from the scores of an earlier run (WORK/loison/scores_*.csv).
Writes paper/analysis/results/loison.csv (numbers only).
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import fft as sfft

from common import RESULTS, SENSOR, WORK, fp
from evaluate import auc, tpr_at
from lineups import pce_fast

LOISON = Path(os.environ.get('LOISON', Path.home() / 'Data/loison')) / 'Apple iPhone 17 Pro Max'
SHAPE = SENSOR[24]
SIZES = (20, 10, 5)
SPLITS = 3
SEED = 2027
OUT = WORK / 'loison'


def grey(path, channel: str) -> np.ndarray:
    img = Image.open(path)
    if channel.startswith('green'):
        return np.asarray(img.convert('RGB'), np.float32)[..., 1]
    return np.asarray(img.convert('L'), np.float32)


def _fingerprints(args):
    """Cleaned fingerprints of one phone from the first n reference photos, for each n and both pipelines."""
    paths, tag = args
    for channel, clean in (('luma', fp.clean_up), ('green', fp.zero_mean)):
        top = np.zeros(SHAPE, np.float64)
        bottom = np.zeros(SHAPE, np.float64)
        for i, p in enumerate(paths, 1):
            photo = grey(p, channel)
            top += fp.noise(photo) * photo
            bottom += photo * photo
            if i in SIZES and (channel == 'luma' or i == max(SIZES)):
                k = (top / (bottom + 1)).astype(np.float32)
                np.save(OUT / f'{tag}_{channel}_{i}.npy', clean(k))
                if channel == 'green':                 # as their code leaves it: no clean-up of the fingerprint
                    np.save(OUT / f'{tag}_greenraw_{i}.npy', k)
    return tag


def _score(args):
    """One test photo against every phone's fingerprints: the higher of the scores as stored and turned by 180°."""
    path, tags = args
    rows = {}
    for channel, window, sizes in (('luma', fp.PEAK, SIZES), ('green', 5, (max(SIZES),)),
                                   ('greenraw', 5, (max(SIZES),))):
        photo = grey(path, channel[:5])
        if photo.shape != SHAPE:                       # stored on its side: turn to the sensor's order
            photo = np.rot90(photo)
        best = {}
        for turned in (photo, photo[::-1, ::-1]):
            turned = np.ascontiguousarray(turned)
            w = fp.noise(turned)                       # row and column means removed
            if channel != 'greenraw':
                w = fp.zero_mean(w)
            fw = sfft.rfft2(w - w.mean(), workers=1)
            for n in sizes:
                for tag in tags:
                    k = np.load(OUT / f'{tag}_{channel}_{n}.npy', mmap_mode='r')
                    v = pce_fast(w, turned * k, fw, window)
                    best[n, tag] = max(best.get((n, tag), -np.inf), v)
        rows[channel] = best
    return rows


def normalised(full: pd.DataFrame) -> pd.DataFrame:
    """Per-fingerprint normalisation (evaluate.py) on these phones: each score minus the mean, over the standard
    deviation, of that fingerprint's scores for the test photos of phones on other iOS versions. Those phones are
    never candidates of the test photo, since ΔsPCE compares phones of one version."""
    m = full.pivot(index='test', columns='candidate', values='pce')
    true = full.groupby('test').true.first().reindex(m.index)
    version = full.groupby('candidate').version.first()
    z = m.copy()
    for c in m.columns:
        cohort = m.loc[(true.map(version) != version[c]).to_numpy(), c]
        z[c] = (m[c] - cohort.mean()) / (cohort.std() + 1e-9)
    return z


def metrics(scores: pd.DataFrame, full: pd.DataFrame = None) -> dict:
    """TPR at 5% FPR and AUC for sPCE and for ΔsPCE with two cohorts, and for the normalised scores with the cohort
    of the same version. scores: test, true, candidate, version, pce; full: the scores of every test photo."""
    m = scores.pivot(index='test', columns='candidate', values='pce')
    true = scores.groupby('test').true.first().reindex(m.index)
    version = scores.groupby('candidate').version.first()
    out = {}
    if full is not None:
        z = normalised(full).loc[m.index]
        same, diff, dsame, ddiff = [], [], [], []
        for t, row in z.iterrows():
            group = [c for c in z.columns if version[c] == version[true[t]]]
            for c in group if len(group) > 1 else []:
                others = [o for o in group if o != c]
                (same if c == true[t] else diff).append(row[c])
                (dsame if c == true[t] else ddiff).append(row[c] - row[others].mean())
        if same:
            same, diff, dsame, ddiff = map(np.array, (same, diff, dsame, ddiff))
            out.update(tpr5_znorm_version=tpr_at(same, diff, 0.05), tpr5_znorm_dspce_version=tpr_at(dsame, ddiff, 0.05),
                       auc_znorm_version=auc(same, diff), auc_znorm_dspce_version=auc(dsame, ddiff))
    for cohort in ('version', 'all'):
        same, diff, dsame, ddiff = [], [], [], []
        for t, row in m.iterrows():
            group = [c for c in m.columns if cohort == 'all' or version[c] == version[true[t]]]
            if len(group) < 2:                         # a phone alone in its iOS version has no cohort
                continue
            for c in group:
                others = [o for o in group if o != c]
                delta = row[c] - row[others].mean()
                (same if c == true[t] else diff).append(row[c])
                (dsame if c == true[t] else ddiff).append(delta)
        same, diff, dsame, ddiff = map(np.array, (same, diff, dsame, ddiff))
        if not len(same):
            continue
        out[f'tpr5_spce_{cohort}'] = tpr_at(same, diff, 0.05)
        out[f'tpr5_dspce_{cohort}'] = tpr_at(dsame, ddiff, 0.05)
        out[f'auc_spce_{cohort}'] = auc(same, diff)
        out[f'auc_dspce_{cohort}'] = auc(dsame, ddiff)
        out[f'pairs_{cohort}'] = f'{len(same)}+{len(diff)}'
    # How unequal are the fingerprints of one version? Scores of different-phone pairs within a version: the ratio
    # of the highest to the lowest fingerprint's mean, and the spread between test photos over that between
    # fingerprints. The per-fingerprint normalisation can only help where the fingerprints differ.
    ratios, spreads = [], []
    for v in sorted(set(version[true])):
        group = [c for c in m.columns if version[c] == v]
        other = m.loc[(true.map(version) == v).to_numpy(), group].copy()
        if len(group) < 2 or other.empty:
            continue
        for c in group:
            other.loc[(true.reindex(other.index) == c).to_numpy(), c] = np.nan
        ratios.append(other.mean(axis=0).max() / other.mean(axis=0).min())
        spreads.append(other.mean(axis=1).std() / other.mean(axis=0).std())
    if ratios:
        out['fingerprint_mean_ratio'], out['photo_over_fingerprint_spread'] = float(np.mean(ratios)), float(np.mean(spreads))
    out['median_same'] = float(np.median([m.loc[t, true[t]] for t in m.index]))
    sv = [m.loc[t, c] for t in m.index for c in m.columns if c != true[t] and version[c] == version[true[t]]]
    out['median_other_same_version'] = float(np.median(sv)) if sv else float('nan')
    return out


SETTINGS = [f'ours-{n}' for n in SIZES] + ['theirs-20', 'theirs-20-zm']


def table(rows):
    out = pd.DataFrame(rows)
    out.round(4).to_csv(RESULTS / 'loison.csv', index=False)
    print(out.groupby(['setting', 'ios'], sort=False)[['tpr5_spce_version', 'tpr5_dspce_version', 'tpr5_znorm_version',
                                                       'tpr5_znorm_dspce_version', 'tpr5_spce_all', 'tpr5_dspce_all',
                                                       'auc_spce_version', 'auc_dspce_version',
                                                       'auc_znorm_dspce_version', 'fingerprint_mean_ratio',
                                                       'photo_over_fingerprint_spread']].median().round(3).to_string())


def metrics_only():
    """Recompute the table from the scores saved by an earlier run."""
    rows = []
    for split in range(SPLITS):
        for setting in SETTINGS:
            scores = pd.read_csv(OUT / f'scores_s{split}_{setting}.csv', dtype={'version': str})
            of = scores.groupby('candidate').version.first()
            for version in ['all'] + sorted(of.unique()):
                sub = scores if version == 'all' else scores[scores.true.map(of) == version]
                rows.append(dict(split=split, setting=setting, ios=version, **metrics(sub, scores)))
    table(rows)


def main():
    OUT.mkdir(exist_ok=True)
    if '--metrics-only' in sys.argv:
        return metrics_only()
    phones = {}
    for folder in sorted(LOISON.glob('*/*')):
        if folder.is_dir():
            files = sorted(folder.glob('*.jpg'))
            if len(files) < 40:                        # originals no longer offered on Flickr
                print(f'{folder.name}: {len(files)} photos, skipped', flush=True)
                continue
            sensor = [p for p in files if Image.open(p).size == (SHAPE[1], SHAPE[0])]
            phones[folder.name] = dict(version=folder.parent.name, files=files, sensor=set(sensor))
            print(f'{folder.parent.name:<8} {folder.name}: {len(files)} photos, {len(sensor)} in sensor order', flush=True)
    rows = []
    with ProcessPoolExecutor(10) as pool:
        for split in range(SPLITS):
            rng = np.random.default_rng([SEED, split])
            ref, tests = {}, []
            for user, ph in phones.items():
                order = [ph['files'][i] for i in rng.permutation(len(ph['files']))]
                ref[user] = [p for p in order if p in ph['sensor']][:max(SIZES)]
                tests += [(p, user) for p in order if p not in set(ref[user])][:20]
            list(pool.map(_fingerprints, [(ref[u], f's{split}_{u}') for u in phones]))
            tags = [f's{split}_{u}' for u in phones]
            got = list(pool.map(_score, [(p, tags) for p, _ in tests]))
            for setting, channel, n in ([(f'ours-{n}', 'luma', n) for n in SIZES]
                                       + [('theirs-20', 'greenraw', max(SIZES)), ('theirs-20-zm', 'green', max(SIZES))]):
                scores = pd.DataFrame([dict(test=i, true=user, candidate=c, version=phones[c]['version'],
                                            pce=g[channel][n, f's{split}_{c}'])
                                       for i, ((_, user), g) in enumerate(zip(tests, got)) for c in phones])
                scores.to_csv(OUT / f'scores_s{split}_{setting}.csv', index=False)
                for version in ['all'] + sorted({p['version'] for p in phones.values()}):
                    sub = scores if version == 'all' else scores[
                        scores.true.map(lambda u: phones[u]['version']) == version]
                    rows.append(dict(split=split, setting=setting, ios=version, **metrics(sub, scores)))
                    r = rows[-1]
                    print(f"split {split} {setting:<10} iOS {version:<7} sPCE {r.get('tpr5_spce_version', np.nan):.3f} → "
                          f"ΔsPCE {r.get('tpr5_dspce_version', np.nan):.3f} (same version), "
                          f"{r['tpr5_spce_all']:.3f} → {r['tpr5_dspce_all']:.3f} (all phones)", flush=True)
            for f in OUT.glob(f's{split}_*.npy'):
                f.unlink()
            pd.DataFrame(rows).round(4).to_csv(RESULTS / 'loison.csv', index=False)
    table(rows)


if __name__ == '__main__':
    main()
