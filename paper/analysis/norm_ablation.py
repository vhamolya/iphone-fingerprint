"""Ablation of the per-fingerprint normalisation: which part of it matters, and how many cohort photos it needs.

From the saved scores of lineups.py (no photos are read). For every model, the 200 line-ups of evaluate.py are drawn
again, and the plain PCE of a test photo against candidate j is corrected with statistics of j's scores on a cohort
of photos from phones outside the line-up:

  none        the plain PCE
  mean+std    (score − mean) / standard deviation        the normalisation of the paper
  mean        score − mean
  std         score / standard deviation
  ratio       score / mean

and with the cohort cut to 5, 10 or 20 photos drawn at random, or all of them (15–43, by model).

Run after lineups.py:  uv run --group paper paper/analysis/norm_ablation.py
Writes paper/analysis/results/norm_ablation.csv (numbers only).
"""
import numpy as np
import pandas as pd

from common import RESULTS, WORK
from lineups import SEED

LINEUP, DRAWS = 15, 200
VARIANTS = {
    'none': lambda x, c: x,
    'mean+std': lambda x, c: (x - c.mean(0)) / (c.std(0) + 1e-9),
    'mean': lambda x, c: x - c.mean(0),
    'std': lambda x, c: x / (c.std(0) + 1e-9),
    'ratio': lambda x, c: x / np.maximum(c.mean(0), 1e-9),
}
SIZES = (5, 10, 20, None)


def rank1(z: np.ndarray, t_idx: np.ndarray) -> tuple[float, float]:
    per_phone = pd.DataFrame(z).groupby(t_idx).mean()
    return (z.argmax(1) == t_idx).mean(), (per_phone.to_numpy().argmax(1) == per_phone.index.to_numpy()).mean()


def run(model: str) -> list[dict]:
    scores = pd.read_csv(WORK / 'lineups' / model.replace(' ', '_') / 'scores.csv')
    empty = set(scores.candidate[scores.plain.isna() | scores.removed.isna()])       # as in evaluate.py
    scores = scores[~scores.candidate.isin(empty) & ~scores.true.isin(empty)]
    keep = {j: i for i, j in enumerate(sorted(scores.candidate.unique()))}
    true = scores.groupby('test').true.first().map(keep).to_numpy()
    m = scores.assign(candidate=scores.candidate.map(keep)).pivot(index='test', columns='candidate',
                                                                  values='plain').to_numpy()
    n = m.shape[1]
    rng = np.random.default_rng([SEED, sum(map(ord, model))])
    got = {}
    for _ in range(DRAWS):
        lineup = rng.choice(n, size=min(LINEUP, n), replace=False)
        tests = np.flatnonzero(np.isin(true, lineup))
        where = {j: i for i, j in enumerate(lineup)}
        t_idx = np.array([where[j] for j in true[tests]])
        outside = rng.permutation(np.flatnonzero(~np.isin(true, lineup)))
        if len(outside) < 10:
            continue
        x = m[np.ix_(tests, lineup)]
        for size in SIZES:
            cohort = m[np.ix_(outside[:size], lineup)]
            for name, f in VARIANTS.items():
                if name == 'none' and size is not None:
                    continue
                got.setdefault((name, size or 0), []).append(rank1(f(x, cohort), t_idx))
    return [dict(model=model, variant=name, cohort=size or 'all', rank1_one=float(np.median([g[0] for g in v])),
                 rank1_five=float(np.median([g[1] for g in v]))) for (name, size), v in got.items()]


def main():
    models = list(pd.read_csv(RESULTS / 'lineups.csv').model)
    out = pd.DataFrame([r for model in models for r in run(model)]).round(4)
    out.to_csv(RESULTS / 'norm_ablation.csv', index=False)
    recent = out.model.str.contains(r'iPhone (?:16|17|18|Air)')
    for label, d in (('from the iPhone 16 on', out[recent]), ('up to the iPhone 15 family', out[~recent])):
        print(label, '(median over models, %)')
        print((100 * d.groupby(['variant', 'cohort'], sort=False)[['rank1_one', 'rank1_five']].median()).round(1)
              .to_string())


if __name__ == '__main__':
    main()
