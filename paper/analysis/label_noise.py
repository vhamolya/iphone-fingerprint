"""What would accounts with two phones cost? A simulation on the line-ups.

A phone in the line-ups is a photographer's account, and an account may hold two phones of one model. Here that
error is made on purpose, for every account at once. The phones of lineups.py are paired at random, and each pair
becomes one account: its fingerprint holds three photos of one phone and two of the other (five in all, as in the
paper), and its test photos are those of both phones. All such accounts of a model form one line-up. The same
number of single phones, from the saved scores of lineups.py, is the reference.

If every account held two phones, the rates would fall from 'one phone' to 'two phones'; a share f of such accounts
moves them about f of the way.

Run after lineups.py:  uv run --group paper paper/analysis/label_noise.py --offline
Writes paper/analysis/results/label_noise.csv (numbers only).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import DATA, RESULTS, SENSOR, WORK, strict_originals
from groundtruth import _fingerprint, _score
from lineups import SEED, plan

MODELS = ['iPhone 13', 'iPhone 14', 'iPhone 14 Pro', 'iPhone 15', 'iPhone 15 Plus', 'iPhone 15 Pro',
          'iPhone 15 Pro Max', 'iPhone 16', 'iPhone 16 Plus', 'iPhone 16 Pro', 'iPhone 16 Pro Max', 'iPhone 16e',
          'iPhone 17', 'iPhone 17 Pro', 'iPhone 17 Pro Max', 'iPhone Air', 'iPhone 17e', 'iPhone 18 Pro',
          'iPhone 18 Pro Max']
DRAWS = 200
OUT = WORK / 'label_noise'


def rates(m: np.ndarray, true: np.ndarray) -> dict:
    other = true[:, None] != np.arange(m.shape[1])[None, :]
    return dict(rank1=float((m.argmax(1) == true).mean()), other_above60=float((m[other] > 60).mean()))


def single(model: str, size: int, rng) -> dict:
    s = pd.read_csv(WORK / 'lineups' / model.replace(' ', '_') / 'scores.csv')
    empty = set(s.candidate[s.plain.isna()])
    s = s[~s.candidate.isin(empty) & ~s.true.isin(empty)]
    keep = {j: i for i, j in enumerate(sorted(s.candidate.unique()))}
    true = s.groupby('test').true.first().map(keep).to_numpy()
    m = s.assign(candidate=s.candidate.map(keep)).pivot(index='test', columns='candidate', values='plain').to_numpy()
    rows = []
    for _ in range(DRAWS):
        lineup = rng.choice(m.shape[1], size=size, replace=False)
        tests = np.flatnonzero(np.isin(true, lineup))
        where = {j: i for i, j in enumerate(lineup)}
        rows.append(rates(m[np.ix_(tests, lineup)], np.array([where[j] for j in true[tests]])))
    return pd.DataFrame(rows).median().to_dict()


def main():
    OUT.mkdir(exist_ok=True)
    s = strict_originals()
    done = RESULTS / 'label_noise.csv'
    rows = pd.read_csv(done).to_dict('records') if done.exists() else []
    with ProcessPoolExecutor(12) as pool:
        for model in MODELS:
            if any(r['model'] == model for r in rows):
                continue
            mp, phones, _ = plan(s, model, np.random.default_rng([SEED, sum(map(ord, model))]))
            phones = [ph for ph in phones if all((DATA / p).exists() for p in ph['fp'])]
            rng = np.random.default_rng([SEED, 2, sum(map(ord, model))])
            order = rng.permutation(len(phones))
            pairs = [(phones[a], phones[b]) for a, b in zip(order[0::2], order[1::2])]
            files = [OUT / f'k{i}.npy' for i in range(len(pairs))]
            used = list(pool.map(_fingerprint, [(a['fp'][:3] + b['fp'][:2], SENSOR[mp], f)
                                                for (a, b), f in zip(pairs, files)]))
            ok = [i for i, u in enumerate(used) if u == 5]
            tests = [(p, n) for n, i in enumerate(ok) for ph in pairs[i] for p in ph['test']]
            got = list(pool.map(_score, [(p, [files[i] for i in ok]) for p, _ in tests]))
            keep = [i for i, g in enumerate(got) if g is not None]
            two = rates(np.array([got[i] for i in keep]), np.array([tests[i][1] for i in keep]))
            one = single(model, len(ok), rng)
            rows.append(dict(model=model, accounts=len(ok), test_photos=len(keep),
                             rank1_one_phone=one['rank1'], rank1_two_phones=two['rank1'],
                             above60_one_phone=one['other_above60'], above60_two_phones=two['other_above60']))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
            pd.DataFrame(rows).round(4).to_csv(done, index=False)


if __name__ == '__main__':
    main()
