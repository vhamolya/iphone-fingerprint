"""Is an account a phone? A check on phones whose identity is certain.

In the line-ups a phone is a photographer's account. The collection also holds 30 phones from the CSAFE data set
whose device is known: ten each of the iPhone 11 Pro, 12 Pro and 14 Pro, with 5-12 photos of natural scenes each
(their photos of blank surfaces are left out, since they give stronger fingerprints than photos in the wild). For
each of the three models:

  devices    line-ups of the ten known devices: five photos build a fingerprint and the other natural photos are
             test photos, in three random splits
  accounts   the account phones of lineups.py, from its saved scores, in random line-ups of ten
  crossed    the known devices' test photos against the account fingerprints of lineups.py: every such pair is
             certain to be two different phones

Each row gives rank-1 identification from one photo and the shares of same-phone and different-phone pairs above 60.

Run after lineups.py:  uv run --group paper paper/analysis/groundtruth.py
Writes paper/analysis/results/groundtruth.csv (numbers only).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import fft as sfft

from common import DATA, RESULTS, SENSOR, WORK, _partial, fetch, fp, strict_originals
from lineups import SEED, pce_fast, plan

MODELS = ['iPhone 11 Pro', 'iPhone 12 Pro', 'iPhone 14 Pro']
FP, SPLITS, LINEUP, DRAWS = 5, 3, 10, 200
OUT = WORK / 'groundtruth'


def _fingerprint(args):
    paths, shape, out = args
    top, bottom, used = _partial((paths, shape))
    if used:
        np.save(out, fp.clean_up((top / (bottom + 1)).astype(np.float32)))
    return used


def _score(args):
    path, files = args
    try:
        photo = fp.load(DATA / path)
    except Exception:
        return None
    if photo.shape != np.load(files[0], mmap_mode='r').shape:
        return None
    w = fp.zero_mean(fp.noise(photo))
    fw = sfft.rfft2(w - w.mean(), workers=1)
    return [pce_fast(w, photo * np.load(f, mmap_mode='r'), fw) for f in files]


def summary(scores: np.ndarray, true: np.ndarray) -> dict:
    same = true[:, None] == np.arange(scores.shape[1])[None, :]
    return dict(rank1=float((scores.argmax(1) == true).mean()), same_above60=float((scores[same] > 60).mean()),
                other_above60=float((scores[~same] > 60).mean()), other_max=float(scores[~same].max()))


def accounts(model: str) -> dict:
    s = pd.read_csv(WORK / 'lineups' / model.replace(' ', '_') / 'scores.csv')
    empty = set(s.candidate[s.plain.isna()])
    s = s[~s.candidate.isin(empty) & ~s.true.isin(empty)]
    keep = {j: i for i, j in enumerate(sorted(s.candidate.unique()))}
    true = s.groupby('test').true.first().map(keep).to_numpy()
    m = s.assign(candidate=s.candidate.map(keep)).pivot(index='test', columns='candidate', values='plain').to_numpy()
    rng, rows = np.random.default_rng(SEED), []
    for _ in range(DRAWS):
        lineup = rng.choice(m.shape[1], size=LINEUP, replace=False)
        tests = np.flatnonzero(np.isin(true, lineup))
        where = {j: i for i, j in enumerate(lineup)}
        rows.append(summary(m[np.ix_(tests, lineup)], np.array([where[j] for j in true[tests]])))
    return dict(phones=m.shape[1], test_photos=len(true), **pd.DataFrame(rows).median().to_dict())


def main():
    OUT.mkdir(exist_ok=True)
    s = strict_originals()
    rows = []
    with ProcessPoolExecutor(12) as pool:
        for model in MODELS:
            t = s[(s.phone == model) & (s.dataset == 'csafe') & s.file_path.str.contains('_natural_')]
            fetch(list(t.file_path), f'groundtruth_{model.replace(" ", "_")}')
            t = t[[(DATA / p).exists() for p in t.file_path]]
            shape = SENSOR[int(t.mp.mode()[0])]
            t = t[(t.file_height == shape[0]) & (t.file_width == shape[1])]     # pixels in sensor order only
            devices = [d for d, g in t.groupby('owner') if len(g) > FP]
            # the account fingerprints of lineups.py, without any that is itself one of the known devices
            _, phones, _ = plan(s, model, np.random.default_rng([SEED, sum(map(ord, model))]))
            owner = s.set_index('file_path').owner
            kdir = WORK / 'lineups' / model.replace(' ', '_')
            theirs = [kdir / f'k{j}.npy' for j, ph in enumerate(phones)
                      if not owner[ph['fp'][0]].startswith('csafe:') and (kdir / f'k{j}.npy').exists()]
            per_split, crossed = [], []
            for split in range(SPLITS):
                rng = np.random.default_rng([SEED, split, sum(map(ord, model))])
                files, tests, jobs = [], [], []
                for i, d in enumerate(devices):
                    paths = list(rng.permutation(t.file_path[t.owner == d].to_numpy()))
                    files.append(OUT / f'k{i}.npy')
                    tests += [(p, i) for p in paths[FP:]]
                    jobs.append((paths[:FP], shape, files[-1]))
                assert all(pool.map(_fingerprint, jobs)), 'a known device has no usable fingerprint photo'
                got = list(pool.map(_score, [(p, files + theirs) for p, _ in tests]))
                ok = [i for i, g in enumerate(got) if g is not None]
                m = np.array([got[i] for i in ok])
                true = np.array([tests[i][1] for i in ok])
                per_split.append(dict(test_photos=len(ok), **summary(m[:, :len(files)], true)))
                crossed.append(m[:, len(files):])
            rows.append(dict(model=model, phones_are='known devices', phones=len(devices),
                             **pd.DataFrame(per_split).median().to_dict()))
            rows.append(dict(model=model, phones_are='accounts', **accounts(model)))
            c = np.concatenate(crossed)
            rows.append(dict(model=model, phones_are='known device against account', phones=len(theirs),
                             test_photos=len(c) // SPLITS, other_above60=float((c > 60).mean()),
                             other_max=float(np.nanmax(c))))
            print(pd.DataFrame(rows[-3:]).round(3).to_string(index=False), flush=True)
            pd.DataFrame(rows).round(4).to_csv(RESULTS / 'groundtruth.csv', index=False)


if __name__ == '__main__':
    main()
