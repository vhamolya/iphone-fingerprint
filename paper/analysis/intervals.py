"""Sampling intervals for the line-ups: a bootstrap over phones, from the saved scores of lineups.py (no photos).

The test photos of one phone are not independent, so the bootstrap resamples phones as sources of test photos (with
replacement) and keeps the candidates of each line-up as they are. For each model it gives the 95% interval of

  rank-1 identification from one photo, plain and with the per-fingerprint normalisation (median over 100 line-ups)
  the share of different-phone pairs above 60

and, for the 12 recent and the 19 older models, the interval of the group medians and of the median gain of the
normalisation.

Run after lineups.py:  uv run --group paper paper/analysis/intervals.py
Writes paper/analysis/results/intervals.csv and intervals_groups.csv (numbers only).
"""
import numpy as np
import pandas as pd

from common import RESULTS, WORK
from lineups import SEED

LINEUP, DRAWS, BOOT = 15, 100, 1000
RECENT = r'iPhone (?:16|17|18|Air)'


def model_draws(model: str, rng) -> dict:
    s = pd.read_csv(WORK / 'lineups' / model.replace(' ', '_') / 'scores.csv')
    empty = set(s.candidate[s.plain.isna() | s.removed.isna()])                      # as in evaluate.py
    s = s[~s.candidate.isin(empty) & ~s.true.isin(empty)]
    keep = {j: i for i, j in enumerate(sorted(s.candidate.unique()))}
    true = s.groupby('test').true.first().map(keep).to_numpy()
    m = s.assign(candidate=s.candidate.map(keep)).pivot(index='test', columns='candidate', values='plain').to_numpy()
    n = m.shape[1]
    hit = {k: np.full((DRAWS, len(true)), np.nan) for k in ('plain', 'norm')}        # line-up × test photo
    for d in range(DRAWS):
        lineup = rng.choice(n, size=min(LINEUP, n), replace=False)
        tests = np.flatnonzero(np.isin(true, lineup))
        cohort = m[np.ix_(np.flatnonzero(~np.isin(true, lineup)), lineup)]
        x = m[np.ix_(tests, lineup)]
        hit['plain'][d, tests] = lineup[x.argmax(1)] == true[tests]
        if len(cohort) >= 10:
            z = (x - cohort.mean(0)) / (cohort.std(0) + 1e-9)
            hit['norm'][d, tests] = lineup[z.argmax(1)] == true[tests]
    other = true[:, None] != np.arange(n)[None, :]
    above, pairs = ((m > 60) & other).sum(1), other.sum(1)
    # weights of the test photos in each bootstrap replicate: how often their phone was drawn
    counts = rng.multinomial(n, np.full(n, 1 / n), size=BOOT)[:, true].astype(float)          # replicate × test
    counts = np.vstack([np.ones(len(true)), counts])                                           # row 0: the sample
    out = {}
    for k, h in hit.items():
        present = ~np.isnan(h)
        rate = (counts @ np.nan_to_num(h).T) / np.maximum(counts @ present.T, 1e-9)            # replicate × line-up
        out[k] = np.median(rate, axis=1)
    out['far60'] = (counts @ above) / (counts @ pairs)
    return out


def main():
    rng = np.random.default_rng(SEED)
    models = list(pd.read_csv(RESULTS / 'lineups.csv').model)
    draws = {model: model_draws(model, rng) for model in models}
    rows = []
    for model, d in draws.items():
        row = dict(model=model)
        for k, x in d.items():
            row[k], (row[f'{k}_lo'], row[f'{k}_hi']) = x[0], np.quantile(x[1:], [0.025, 0.975])
        rows.append(row)
    pd.DataFrame(rows).round(4).to_csv(RESULTS / 'intervals.csv', index=False)
    groups = []
    for label, names in (('from the iPhone 16 on', [m for m in models if pd.Series([m]).str.contains(RECENT)[0]]),
                         ('up to the iPhone 15 family', [m for m in models if not pd.Series([m]).str.contains(RECENT)[0]])):
        stack = {k: np.array([draws[m][k] for m in names]) for k in ('plain', 'norm', 'far60')}
        stack['gain'] = stack['norm'] - stack['plain']
        row = dict(models=label, n=len(names))
        for k, x in stack.items():
            med = np.median(x, axis=0)                              # the group median in every replicate
            row[k], (row[f'{k}_lo'], row[f'{k}_hi']) = med[0], np.quantile(med[1:], [0.025, 0.975])
        groups.append(row)
    groups = pd.DataFrame(groups).round(4)
    groups.to_csv(RESULTS / 'intervals_groups.csv', index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(groups.T.to_string())


if __name__ == '__main__':
    main()
