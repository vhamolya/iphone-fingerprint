"""Does a larger pool of strangers remove more of the shared pattern?

lineups.py estimates the shared pattern S of a model from 100 strangers of that model. The ten models of the
iPhone 16 and 17 families carry one pattern (pattern_structure.py), so here one pool combines them: the photos of
those models that an earlier run downloaded, plus up to three photos each of further photographers up to POOL
photos, less
the photos of every photographer who is a phone in any of the ten line-ups. S is estimated from the first 300, 1,000 and 2,700 and from all photos of the pool in one random order, and the
test photos of each line-up are scored again with that S projected out of the residual and of the fingerprint.
Phones, fingerprints and test photos are those of lineups.py; the metrics are those of evaluate.py.

Run: uv run --group paper paper/analysis/big_pool.py [--dry-run | --fetch-only | --offline | --restart]
(after lineups.py for the ten models)
Writes paper/analysis/results/big_pool.csv (numbers only).
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import fft as sfft

from common import DATA, RESULTS, SENSOR, WORK, _partial, fetch, fp, strict_originals, usable_on_disk  # noqa: E402
from evaluate import SEED as EVAL_SEED, evaluate  # noqa: E402
from lineups import SEED, pce_fast, plan, project_out  # noqa: E402

MODELS = ['iPhone 16', 'iPhone 16 Plus', 'iPhone 16 Pro', 'iPhone 16 Pro Max', 'iPhone 16e', 'iPhone 17',
          'iPhone 17 Pro', 'iPhone 17 Pro Max', 'iPhone Air', 'iPhone 17e']
POOL = 6000                            # photos in the pool
PER_OWNER = 3                          # photos of one photographer in it, at most
SIZES = (300, 1000, 2700, None)        # None: the whole pool
SHAPE = SENSOR[24]
OUT = WORK / 'big_pool'


def _score(args):
    """One test photo against every candidate with each S projected out; the plain score of candidate 0 as a check."""
    path, kdir, n, names = args
    try:
        photo = fp.load(DATA / path)
    except Exception:
        return None
    if photo.shape != SHAPE:
        return None
    ks = [np.asarray(np.load(kdir / f'k{j}.npy', mmap_mode='r')) for j in range(n)]
    w = fp.zero_mean(fp.noise(photo))
    out = dict(check=pce_fast(w, photo * ks[0]))
    for name in names:
        s = np.load(OUT / f's_{name}.npy')
        w_removed = project_out(w, photo * s)
        fw = sfft.rfft2(w_removed - w_removed.mean(), workers=1)
        out[name] = [pce_fast(w_removed, photo * project_out(k, s), fw) for k in ks]
    return out


def pool_photos(s: pd.DataFrame):
    """The line-up plans of the ten models and the pool: usable photos of those models on disk whose photographer is
    not a phone in any of the ten line-ups, in one random order. Downloads up to POOL photos unless --offline."""
    owner = s.set_index('file_path').owner
    plans = {}
    for model in MODELS:
        mp, phones, _ = plan(s, model, np.random.default_rng([SEED, sum(map(ord, model))]))
        assert SENSOR[mp] == SHAPE, model
        plans[model] = phones
    in_lineups = {owner[ph['fp'][0]] for phones in plans.values() for ph in phones}
    t = s[s.phone.isin(MODELS) & (s.mp == 24) & ~s.owner.isin(in_lineups)]
    have = t[t.file_path.isin(usable_on_disk(t))]
    # further photos: first one each of new photographers, then second and third photos, up to PER_OWNER each
    rest = t[~t.file_path.isin(have.file_path)].sample(frac=1, random_state=SEED)
    rest = rest.assign(nth=rest.groupby('owner').cumcount() + rest.owner.map(have.owner.value_counts()).fillna(0))
    more = rest[rest.nth < PER_OWNER].sort_values('nth', kind='stable').head(max(POOL - len(have), 0))
    print(f'{len(have)} photos on disk, {len(more)} to download, {more.file_bytes.sum() / 1e9:.1f} GB', flush=True)
    if '--dry-run' not in sys.argv:
        fetch(list(more.file_path), 'big_pool')
    t = t[t.file_path.isin(usable_on_disk(pd.concat([have, more])))].sample(frac=1, random_state=SEED)
    return plans, t


def main():
    OUT.mkdir(exist_ok=True)
    plans, t = pool_photos(strict_originals())
    if '--fetch-only' in sys.argv:
        return
    sizes = [n or len(t) for n in SIZES]
    print(f'pool: {len(t)} photos by {t.owner.nunique()} photographers; per model:', flush=True)
    print(t.groupby('phone').agg(photos=('id', 'size'), photographers=('owner', 'nunique')).to_string(), flush=True)
    if '--dry-run' in sys.argv:
        return
    rows = []
    with ProcessPoolExecutor(14) as pool:
        done = OUT / 'used.json'       # an interrupted run continues from its saved patterns and finished models
        if done.exists() and '--restart' not in sys.argv:
            pool_used = {int(n): u for n, u in json.loads(done.read_text()).items()}
            assert sorted(pool_used) == sizes, 'the pool has changed: run with --restart'
            if (RESULTS / 'big_pool.csv').exists():
                rows = pd.read_csv(RESULTS / 'big_pool.csv').to_dict('records')
        else:
            paths = list(t.file_path)
            chunks = [paths[i:i + 10] for i in range(0, len(paths), 10)]
            top = bottom = 0
            seen = used = 0
            pool_used = {}
            for chunk, (a, b, u) in zip(chunks, pool.map(_partial, [(c, SHAPE) for c in chunks])):
                top, bottom, seen, used = top + a, bottom + b, seen + len(chunk), used + u
                for n in sizes:
                    if seen == n or (seen > n and n not in pool_used):
                        pool_used[n] = used
                        np.save(OUT / f's_{n}.npy', fp.clean_up((top / (bottom + 1)).astype(np.float32)))
                        print(f'S from {used} photos saved', flush=True)
            done.write_text(json.dumps(pool_used))
        for model, phones in plans.items():
            if any(r['model'] == model for r in rows):
                continue
            kdir = WORK / 'lineups' / model.replace(' ', '_')
            old = pd.read_csv(kdir / 'scores.csv')
            jobs = [(p, kdir, len(phones), sizes) for ph in phones for p in ph['test']]
            owners = [j for j, ph in enumerate(phones) for _ in ph['test']]
            scores = {n: [] for n in sizes}
            test = 0
            for true, result in zip(owners, pool.map(_score, jobs)):
                if result is None:
                    continue
                was = old[(old.test == test) & (old.candidate == 0)].plain.iloc[0]
                assert np.isclose(result['check'], was, rtol=1e-3, atol=1e-2, equal_nan=True), (model, test, result['check'], was)
                for n in sizes:
                    scores[n] += [dict(test=test, true=true, candidate=j, plain=v, removed=v)
                                  for j, v in enumerate(result[n])]
                test += 1
            assert test == old.test.nunique(), (model, test, old.test.nunique())
            for n in sizes:
                d = pd.DataFrame(scores[n])
                d.to_csv(OUT / f"scores_{model.replace(' ', '_')}_{pool_used[n]}.csv", index=False)   # private
                r = evaluate(model, d, np.random.default_rng([EVAL_SEED, sum(map(ord, model))]))
                rows.append(dict(model=model, pool_photos=pool_used[n], other_median=d[d.true != d.candidate].plain.median(),
                                 **{k.replace('_plain', ''): r[k] for k in (
                                     'phones', 'test_photos', 'rank1_plain1', 'rank1_plain5', 'far60_plain',
                                     'tpr60_plain', 'tpr5_plain', 'tpr5_dspce', 'auc_plain', 'auc_dspce',
                                     # the per-fingerprint normalisation of evaluate.py on top of the projection
                                     'rank1_znorm1', 'rank1_znorm5', 'tpr5_znorm+dspce', 'auc_znorm+dspce')}))
                print(rows[-1], flush=True)
            pd.DataFrame(rows).round(4).to_csv(RESULTS / 'big_pool.csv', index=False)
    out = pd.DataFrame(rows)
    print(out.groupby('pool_photos')[['rank11', 'rank15', 'far60', 'tpr5', 'tpr5_dspce', 'auc', 'other_median']]
          .median().round(3).to_string())


if __name__ == '__main__':
    main()
