"""Metrics for the line-ups of lineups.py: rank-1 identification and verification, for six scores.

  plain           PCE after the clean-up
  dspce           ΔsPCE: plain minus its mean over the other phones of the line-up (Loison et al., 2026)
  removed         PCE with the strangers' shared pattern projected out
  removed+dspce   both
  znorm           plain, normalised per fingerprint: minus the mean and divided by the standard deviation of that
                  fingerprint's scores for a cohort of photos from other phones of the model. The cohort is the test
                  photos of the phones that are not in the line-up, so it never holds a photo of a candidate.
  znorm+dspce     znorm, then the ΔsPCE step: normalised per fingerprint and per test photo

Within one line-up, ΔsPCE shifts every candidate's score of a test photo by the same amount, so it never changes
which phone ranks first. It changes verification, where one threshold applies to every test photo. The
per-fingerprint normalisation does change ranks: a fingerprint that carries more of the shared pattern scores high
against every photo of the model, and the normalisation takes that out.

Run: uv run --group paper paper/analysis/evaluate.py
Writes paper/analysis/results/lineups.csv (numbers only).
"""
import numpy as np
import pandas as pd

from common import RESULTS, WORK

LINEUP = 15
DRAWS = 200
SEED = 2027
THRESHOLD = 60


def tpr_at(same, diff, fpr):
    t = np.quantile(diff, 1 - fpr)
    return float((same > t).mean())


def eer(same, diff):
    ts = np.quantile(np.r_[same, diff], np.linspace(0, 1, 401))
    gaps = [abs((diff > t).mean() - (same <= t).mean()) for t in ts]
    t = ts[int(np.argmin(gaps))]
    return float(((diff > t).mean() + (same <= t).mean()) / 2)


def auc(same, diff):
    ranks = pd.Series(np.r_[same, diff]).rank().to_numpy()
    return float((ranks[:len(same)].sum() - len(same) * (len(same) + 1) / 2) / (len(same) * len(diff)))


def evaluate(model: str, scores: pd.DataFrame, rng) -> dict:
    # A phone none of whose fingerprint photos was usable has K̂ = 0 and NaN scores: drop it and its test photos.
    empty = set(scores.candidate[scores.plain.isna() | scores.removed.isna()])
    scores = scores[~scores.candidate.isin(empty) & ~scores.true.isin(empty)].copy()
    keep = sorted(scores.candidate.unique())
    scores['candidate'] = scores.candidate.map({j: i for i, j in enumerate(keep)})
    scores['true'] = scores.true.map({j: i for i, j in enumerate(keep)})
    n = scores.candidate.nunique()
    true = scores.groupby('test').true.first().to_numpy()
    mats = {v: scores.pivot(index='test', columns='candidate', values=v).to_numpy() for v in ('plain', 'removed')}
    acc = {k: [] for k in ('plain1', 'removed1', 'plain5', 'removed5', 'znorm1', 'znorm5')}
    ver = {k: ([], []) for k in ('plain', 'dspce', 'removed', 'removed+dspce', 'znorm', 'znorm+dspce')}
    for _ in range(DRAWS):
        lineup = rng.choice(n, size=min(LINEUP, n), replace=False)
        tests = np.flatnonzero(np.isin(true, lineup))
        where = {j: i for i, j in enumerate(lineup)}
        t_idx = np.array([where[j] for j in true[tests]])
        for v, m in mats.items():
            sub = m[np.ix_(tests, lineup)]
            acc[f'{v}1'].append((sub.argmax(1) == t_idx).mean())
            # five test photos: the mean score of a phone's test photos against each candidate
            per_phone = pd.DataFrame(sub).groupby(t_idx).mean()
            acc[f'{v}5'].append((per_phone.to_numpy().argmax(1) == per_phone.index.to_numpy()).mean())
            d = sub - (sub.sum(1, keepdims=True) - sub) / (sub.shape[1] - 1)
            same = np.zeros(sub.shape, bool)
            same[np.arange(len(tests)), t_idx] = True
            for name, x in ((v, sub), (f'{v}+dspce' if v == 'removed' else 'dspce', d)):
                ver[name][0].append(x[same])
                ver[name][1].append(x[~same])
        # per-fingerprint normalisation, from the photos of phones outside the line-up
        cohort = mats['plain'][np.ix_(np.flatnonzero(~np.isin(true, lineup)), lineup)]
        if len(cohort) < 10:
            continue
        z = (mats['plain'][np.ix_(tests, lineup)] - cohort.mean(0)) / (cohort.std(0) + 1e-9)
        acc['znorm1'].append((z.argmax(1) == t_idx).mean())
        per_phone = pd.DataFrame(z).groupby(t_idx).mean()
        acc['znorm5'].append((per_phone.to_numpy().argmax(1) == per_phone.index.to_numpy()).mean())
        dz = z - (z.sum(1, keepdims=True) - z) / (z.shape[1] - 1)
        for name, x in (('znorm', z), ('znorm+dspce', dz)):
            ver[name][0].append(x[same])
            ver[name][1].append(x[~same])
    row = dict(model=model, phones=n, test_photos=len(true), chance=1 / min(LINEUP, n),
               cohort_photos=int(np.median([(~np.isin(true, rng.choice(n, size=min(LINEUP, n), replace=False))).sum()
                                            for _ in range(50)])))
    for k, vals in acc.items():
        row[f'rank1_{k}'] = float(np.median(vals))
        row[f'rank1_{k}_lo'], row[f'rank1_{k}_hi'] = np.quantile(vals, [0.025, 0.975])
    for name, (same, diff) in ver.items():
        same, diff = np.concatenate(same), np.concatenate(diff)
        row[f'auc_{name}'] = auc(same, diff)
        row[f'eer_{name}'] = eer(same, diff)
        row[f'tpr1_{name}'] = tpr_at(same, diff, 0.01)
        row[f'tpr5_{name}'] = tpr_at(same, diff, 0.05)
        if name in ('plain', 'removed'):
            row[f'far60_{name}'] = float((diff > THRESHOLD).mean())
            row[f'tpr60_{name}'] = float((same > THRESHOLD).mean())
    # How unequal are the fingerprints? Each fingerprint's mean score against the photos of all other phones.
    other = np.array([mats['plain'][true != j, j].mean() for j in range(n)])
    row['other_fp_min'], row['other_fp_median'], row['other_fp_max'] = other.min(), np.median(other), other.max()
    return row


def main():
    rows = []
    for path in sorted((WORK / 'lineups').glob('*/scores.csv')):
        model = path.parent.name.replace('_', ' ')
        # one seed per model, so adding a model does not change the others' line-ups
        rows.append(evaluate(model, pd.read_csv(path), np.random.default_rng([SEED, sum(map(ord, model))])))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RESULTS / 'lineups.csv', index=False)
    cols = ['model', 'phones', 'test_photos', 'rank1_plain1', 'rank1_removed1', 'rank1_plain5', 'rank1_removed5',
            'rank1_znorm1', 'rank1_znorm5', 'far60_plain', 'tpr5_plain', 'tpr5_dspce', 'tpr5_removed',
            'tpr5_znorm', 'tpr5_znorm+dspce', 'auc_znorm+dspce']
    print(out[cols].to_string(index=False))


if __name__ == '__main__':
    main()
