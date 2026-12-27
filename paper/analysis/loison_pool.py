"""An independent test of the two corrections: the iPhone 17 Pro Max phones of Loison et al. as test set, with the
shared pattern and the normalisation cohort taken from our collection.

In lineups.py and big_pool.py the pool of strangers, the cohort and the test photos come from one collection. Here
the phones, their reference photos and their test photos are those of Loison et al. (loison.py: 20 reference and 20
test photos per phone, three random splits, each test photo scored as stored and turned by 180°), and

  S        the shared pattern from the pool of big_pool.py (photos of ten models from our collection)
  cohort   the test photos of the iPhone 17 Pro Max line-up of lineups.py

Their Flickr accounts also appear in our collection, so every photo of those accounts is left out of S and of the
cohort. Scores: the signed PCE, with S projected out, with the per-fingerprint normalisation on the cohort, and
both; each alone and followed by the ΔsPCE step. Candidates: the phones of the same iOS version (their protocol),
or all nine phones.

Run: uv run --group paper paper/analysis/loison_pool.py      (after loison.py's download and big_pool.py)
Writes paper/analysis/results/loison_pool.csv (numbers only).
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy import fft as sfft

sys.argv.append('--offline')           # only photos that the earlier runs downloaded

from big_pool import pool_photos  # noqa: E402
from common import DATA, RESULTS, WORK, _partial, fp, strict_originals  # noqa: E402
from evaluate import auc, tpr_at  # noqa: E402
from lineups import pce_fast, project_out  # noqa: E402
from loison import LOISON, SEED, SHAPE, SPLITS, grey  # noqa: E402

SIZES = (20, 5)
OUT = WORK / 'loison_pool'


def _fingerprints(args):
    paths, tag = args
    s = np.load(OUT / 's.npy')
    top = np.zeros(SHAPE, np.float64)
    bottom = np.zeros(SHAPE, np.float64)
    for i, p in enumerate(paths, 1):
        photo = grey(p, 'luma')
        top += fp.noise(photo) * photo
        bottom += photo * photo
        if i in SIZES:
            k = fp.clean_up((top / (bottom + 1)).astype(np.float32))
            np.save(OUT / f'{tag}_{i}.npy', k)
            np.save(OUT / f'{tag}_{i}_removed.npy', project_out(k, s).astype(np.float32))


def _score(args):
    """One photo against every fingerprint, plain and with S projected out: the higher score of two orientations."""
    path, tags = args
    try:
        photo = grey(path, 'luma')
    except Exception:
        return None
    if photo.shape != SHAPE:
        photo = np.rot90(photo)
    if photo.shape != SHAPE:
        return None
    s = np.load(OUT / 's.npy')
    best = {}
    for turned in (photo, photo[::-1, ::-1]):
        turned = np.ascontiguousarray(turned)
        w = fp.zero_mean(fp.noise(turned))
        w_removed = project_out(w, turned * s)
        for kind, x, suffix in (('plain', w, ''), ('removed', w_removed, '_removed')):
            fx = sfft.rfft2(x - x.mean(), workers=1)
            for n in SIZES:
                for tag in tags:
                    v = pce_fast(x, turned * np.load(OUT / f'{tag}_{n}{suffix}.npy', mmap_mode='r'), fx)
                    best[kind, n, tag] = max(best.get((kind, n, tag), -np.inf), v)
    return best


def metrics(m: np.ndarray, cohort: np.ndarray, true: np.ndarray, groups: list[list[int]]) -> dict:
    """m: tests × candidates; cohort: cohort photos × candidates; groups: the candidate sets (one per iOS version, or
    one with every phone). A test photo is compared with the candidates of its own phone's group."""
    z = (m - cohort.mean(0)) / (cohort.std(0) + 1e-9)
    out = {}
    for name, x in (('', m), ('znorm', z)):
        same, diff, dsame, ddiff, hits = [], [], [], [], []
        for group in groups:
            tests = np.flatnonzero(np.isin(true, group))
            sub = x[np.ix_(tests, group)]
            d = sub - (sub.sum(1, keepdims=True) - sub) / (len(group) - 1)
            mine = np.array(group)[None, :] == true[tests][:, None]
            same.append(sub[mine]), diff.append(sub[~mine]), dsame.append(d[mine]), ddiff.append(d[~mine])
            hits.append(np.array(group)[sub.argmax(1)] == true[tests])
        same, diff, dsame, ddiff = map(np.concatenate, (same, diff, dsame, ddiff))
        key = f'_{name}' if name else ''
        out[f'tpr5{key}'], out[f'tpr5{key}_dspce'] = tpr_at(same, diff, 0.05), tpr_at(dsame, ddiff, 0.05)
        out[f'auc{key}'], out[f'auc{key}_dspce'] = auc(same, diff), auc(dsame, ddiff)
        out[f'rank1{key}'] = float(np.concatenate(hits).mean())
        if not name:
            out['far60'], out['tpr60'] = float((diff > 60).mean()), float((same > 60).mean())
            out['other_median'] = float(np.median(diff))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    phones = {}
    for folder in sorted(LOISON.glob('*/*')):
        files = sorted(folder.glob('*.jpg')) if folder.is_dir() else []
        if len(files) >= 40:
            sensor = {p for p in files if Image.open(p).size == (SHAPE[1], SHAPE[0])}
            phones[folder.name] = dict(version=folder.parent.name, files=files, sensor=sensor)
    theirs = {f.name for f in LOISON.glob('*/*')}                  # every account of theirs, used here or not
    s = strict_originals()
    plans, pool_t = pool_photos(s)
    owner = s.set_index('file_path').owner
    pool_t = pool_t[~pool_t.owner.isin(theirs)]
    cohort = [DATA / p for ph in plans['iPhone 17 Pro Max'] for p in ph['test']
              if owner[p] not in theirs and (DATA / p).exists()]
    users = list(phones)
    versions = sorted({p['version'] for p in phones.values()})
    by_version = [[i for i, u in enumerate(users) if phones[u]['version'] == v] for v in versions]
    by_version = [g for g in by_version if len(g) > 1]
    rows = []
    with ProcessPoolExecutor(12) as pool:
        if not (OUT / 's.npy').exists():
            paths = list(pool_t.file_path)
            top = bottom = 0
            used = 0
            for a, b, u in pool.map(_partial, [(paths[i:i + 10], SHAPE) for i in range(0, len(paths), 10)]):
                top, bottom, used = top + a, bottom + b, used + u
            np.save(OUT / 's.npy', fp.clean_up((top / (bottom + 1)).astype(np.float32)))
            (OUT / 'used.txt').write_text(str(used))
        print(f'S from {(OUT / "used.txt").read_text()} photos; cohort of {len(cohort)} photos; '
              f'{len(users)} phones', flush=True)
        for split in range(SPLITS):
            rng = np.random.default_rng([SEED, split])             # the splits of loison.py
            ref, tests = {}, []
            for user, ph in phones.items():
                order = [ph['files'][i] for i in rng.permutation(len(ph['files']))]
                ref[user] = [p for p in order if p in ph['sensor']][:max(SIZES)]
                tests += [(p, user) for p in order if p not in set(ref[user])][:20]
            tags = [f's{split}_{u}' for u in users]
            list(pool.map(_fingerprints, [(ref[u], t) for u, t in zip(users, tags)]))
            got = list(pool.map(_score, [(p, tags) for p, _ in tests]))
            got_cohort = [g for g in pool.map(_score, [(p, tags) for p in cohort]) if g is not None]
            true = np.array([users.index(u) for _, u in tests])
            for n in SIZES:
                for kind in ('plain', 'removed'):
                    m = np.array([[g[kind, n, t] for t in tags] for g in got])
                    c = np.array([[g[kind, n, t] for t in tags] for g in got_cohort])
                    for name, groups in (('same iOS version', by_version), ('nine phones', [list(range(len(users)))])):
                        rows.append(dict(split=split, photos=n, candidates=name, score=kind, cohort_photos=len(c),
                                         **metrics(m, c, true, groups)))
                        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            for f in OUT.glob(f's{split}_*.npy'):
                f.unlink()
            pd.DataFrame(rows).round(4).to_csv(RESULTS / 'loison_pool.csv', index=False)
    out = pd.DataFrame(rows)
    print(out.groupby(['photos', 'candidates', 'score'], sort=False).median(numeric_only=True).round(3).T.to_string())


if __name__ == '__main__':
    main()
