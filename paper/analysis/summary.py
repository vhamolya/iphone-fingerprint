"""Every number the paper quotes, recomputed from the committed results (no photos needed).

Each block names the place in the paper. The last block prints the rows of the line-up table as LaTeX.

Run: uv run --group paper paper/analysis/summary.py
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parent / 'results'
RECENT = r'iPhone (?:16|17|18|Air)'
OLDER = ['6s', '7', '8', 'X', 'XR', 'XS', '11', '11 Pro', 'SE (2nd generation)', '12', '12 Pro', '13', '13 Pro', '14',
         '14 Pro', '15', '15 Plus', '15 Pro', '15 Pro Max']
LATER = ['16', '16 Plus', '16 Pro', '16 Pro Max', '16e', '17', '17 Pro', '17 Pro Max', 'Air', '17e', '18 Pro',
         '18 Pro Max']
pd.set_option('display.width', 250)


def head(title):
    print(f'\n=== {title} ===')


def span(x):
    return pd.Series(x).agg(['size', 'min', 'median', 'max']).round(1).to_dict()


def collection():
    head('Section 4: the collection')
    print(pd.read_csv(R / 'collection.csv').to_string(index=False))


def strangers():
    head('Figure 1 and Section 5.1: strangers test, 44 models')
    d = pd.read_csv(R / 'strangers_all.csv')
    m = d.groupby('model', sort=False).pce.median()
    recent = m.index.str.contains(RECENT)
    print(m.round(1).to_string())
    print('up to the iPhone 15 family:', span(m[~recent]), '\nfrom the iPhone 16 on:', span(m[recent]))
    print('photos per group:', d[['photos_a', 'photos_b']].min().min(), 'to', d[['photos_a', 'photos_b']].max().max())
    head('Table 2: strangers test by iOS version')
    d = pd.read_csv(R / 'strangers_by_ios.csv')
    t = d.groupby(['model', 'ios_major'], sort=False).pce.median().unstack()
    print(t.round(0).to_string())
    cells = t.stack()
    recent = cells.index.get_level_values(0).str.contains(RECENT)
    print('older cells:', span(cells[~recent]), '\nolder cells on iOS 18 and 26:',
          span(cells[~recent & cells.index.get_level_values(1).isin([18, 26])]), '\nrecent cells:', span(cells[recent]))
    if (R / 'portrait_share.csv').exists():
        head('Section 4: portrait-mode photos in the strangers test')
        print(pd.read_csv(R / 'portrait_share.csv').to_string(index=False))


def pattern():
    head('Section 5.1: one pattern across models')
    t = pd.read_csv(R / 'pattern_across_models.csv', index_col=0)
    fam = [m for m in t.index if any(k in m for k in ('16', '17', 'Air'))]
    old, new = ['iPhone 15', 'iPhone 15 Pro'], ['iPhone 18 Pro', 'iPhone 18 Pro Max']
    print('16 and 17 families, pairs of models:', span([t.loc[a, b] for a, b in itertools.combinations(fam, 2)]))
    print('iPhone 15 and 15 Pro against them:', span(t.loc[old, fam].values.ravel()), '; each other:', t.loc[old[0], old[1]])
    print('iPhone 18 Pro models against them:', span(t.loc[new, fam].values.ravel()), '; each other:', t.loc[new[0], new[1]])
    head('Section 5.1: the same pattern on every iOS version')
    c = pd.read_csv(R / 'cross_ios.csv')
    print(c.groupby(['data', 'kind']).pce.agg(['size', 'min', 'median', 'max']).round(0).to_string())
    head('Section 5.1: coherence by radial frequency')
    print(pd.read_csv(R / 'pattern_by_frequency.csv').to_string(index=False))


def proraw():
    head('Table 3 and Section 5.3: Apple ProRAW')
    print(pd.read_csv(R / 'iraw_halves.csv').groupby('kind').pce.agg(['size', 'min', 'median', 'max']).round(0).to_string())
    print(pd.read_csv(R / 'iraw_scenes.csv').to_string(index=False))


def lineups():
    head('Tables 4 and 8, Sections 5.3-5.4: line-ups and mitigations')
    d = pd.read_csv(R / 'lineups.csv').set_index('model')
    old, new = ['iPhone ' + m for m in OLDER], ['iPhone ' + m for m in LATER]
    assert set(d.index) == set(old + new), set(d.index) ^ set(old + new)
    cols = ['phones', 'test_photos', 'cohort_photos', 'rank1_plain1', 'rank1_plain5', 'rank1_removed1',
            'rank1_removed5', 'rank1_znorm1', 'rank1_znorm5', 'far60_plain', 'far60_removed', 'tpr60_plain',
            'tpr5_plain', 'tpr5_dspce', 'tpr5_removed+dspce', 'tpr5_znorm', 'tpr5_znorm+dspce', 'auc_plain',
            'auc_dspce', 'auc_znorm+dspce', 'other_fp_min', 'other_fp_median', 'other_fp_max']
    for name, g in (('up to the iPhone 15 family', old), ('from the iPhone 16 on', new)):
        print(name)
        print(d.loc[g, cols].agg(['min', 'median', 'max']).T.round(3).to_string())
    print('change, in points or AUC, as min / median / max:')
    for a, b in (('rank1_removed1', 'rank1_plain1'), ('rank1_znorm1', 'rank1_plain1'), ('rank1_znorm5', 'rank1_plain5'),
                 ('tpr5_dspce', 'tpr5_plain'), ('tpr5_removed+dspce', 'tpr5_dspce'), ('tpr5_znorm+dspce', 'tpr5_plain'),
                 ('auc_dspce', 'auc_plain'), ('auc_znorm+dspce', 'auc_plain')):
        print(f'  {a} - {b}:  recent', (d.loc[new, a] - d.loc[new, b]).agg(['min', 'median', 'max']).round(3).tolist(),
              ' older', (d.loc[old, a] - d.loc[old, b]).agg(['min', 'median', 'max']).round(3).tolist())
    print('\nLaTeX rows of Table 8:')
    pct = lambda v: f'{100 * v:.0f}'
    for g in (old, new):
        for m in g:
            r = d.loc[m]
            name = m.replace('iPhone ', 'iPhone~').replace('(2nd generation)', '(2nd gen.)')
            print(f"    {name:<22} & {int(r.phones)} & {int(r.test_photos)} & {pct(r.rank1_plain1)} & "
                  f"{pct(r.rank1_plain5)} & {100 * r.far60_plain:.1f} & {pct(r.tpr5_plain)} & {r.auc_plain:.2f} & "
                  f"{pct(r.tpr5_dspce)} & {r.auc_dspce:.2f} & {pct(r.rank1_znorm1)} & {pct(r.rank1_znorm5)} & "
                  f"{pct(r['tpr5_znorm+dspce'])} & {r['auc_znorm+dspce']:.2f} \\\\")
        print('    \\midrule')


def loison():
    head('Table 9: the photos of Loison et al. (median of three splits)')
    cols = ['tpr5_spce_version', 'tpr5_dspce_version', 'tpr5_znorm_version', 'tpr5_znorm_dspce_version',
            'auc_dspce_version', 'auc_znorm_dspce_version', 'tpr5_spce_all', 'tpr5_dspce_all', 'median_same',
            'median_other_same_version']
    d = pd.read_csv(R / 'loison.csv')
    print(d.groupby(['setting', 'ios'], sort=False)[cols].median().round(3).to_string())
    print('why the normalisation helps or not: spread of the fingerprints, and of the photos relative to it')
    print(d.groupby(['setting', 'ios'], sort=False)[['fingerprint_mean_ratio', 'photo_over_fingerprint_spread']]
          .median().round(2).to_string())
    head('Section 5.4: independent test, pattern and cohort from our collection on the phones of Loison et al.')
    d = pd.read_csv(R / 'loison_pool.csv')
    print(d.groupby(['photos', 'candidates', 'score'], sort=False).median(numeric_only=True).drop(columns='split')
          .round(3).T.to_string())


def denoisers():
    head('Section 5.1: the strangers test with three noise filters (median of three splits)')
    d = pd.read_csv(R / 'denoisers_strangers.csv')
    filters = ['wavelet', 'wiener', 'gaussian']
    m = d.groupby('model', sort=False)[filters].median()
    recent = m.index.str.contains(RECENT)
    print(m.round(1).to_string())
    for f in filters:
        print(f'{f}: up to the iPhone 15 family', span(m.loc[~recent, f]), '; from the iPhone 16 on', span(m.loc[recent, f]))
    head('Section 5.3: line-ups with three noise filters')
    print(pd.read_csv(R / 'denoisers_lineups.csv').round(3).to_string(index=False))
    head('Section 5.1: the strangers test with DRUNet, central 2048 x 2048 pixels (median of three splits)')
    m = pd.read_csv(R / 'denoiser_drunet.csv').groupby('model', sort=False)[['wavelet', 'drunet']].median()
    recent = m.index.str.contains(RECENT)
    print(m.round(1).to_string())
    for f in m:
        print(f'{f}: up to the iPhone 15 family', span(m.loc[~recent, f]), '; from the iPhone 16 on', span(m.loc[recent, f]))
    print('DRUNet over wavelet, recent models:', span(m.drunet[recent] / m.wavelet[recent]))


def big_pool():
    head('Table 5 and Section 5.4: projecting out a pattern from a larger, cross-model pool (ten models of the 16 and 17 families)')
    d = pd.read_csv(R / 'big_pool.csv')
    cols = ['rank11', 'rank15', 'far60', 'tpr60', 'tpr5', 'tpr5_dspce', 'auc', 'auc_dspce', 'rank1_znorm1',
            'rank1_znorm5', 'tpr5_znorm+dspce', 'auc_znorm+dspce', 'other_median']
    print(d.groupby('pool_photos')[cols].agg(['min', 'median', 'max']).round(3).T.to_string())
    base = pd.read_csv(R / 'lineups.csv').set_index('model').loc[d.model.unique()]
    print('same line-ups, no projection:', base[['rank1_plain1', 'rank1_plain5', 'far60_plain', 'tpr60_plain',
                                                 'tpr5_plain', 'tpr5_dspce', 'auc_plain', 'rank1_znorm1',
                                                 'rank1_znorm5']].median().round(3).to_dict())
    print('same line-ups, 100 strangers of the model:', base[['rank1_removed1', 'rank1_removed5', 'far60_removed',
                                                              'tpr5_removed', 'auc_removed']].median().round(3).to_dict())
    big = d[d.pool_photos == d.pool_photos.max()].set_index('model')
    print('rank-1 change with the whole pool, points:', (100 * (big.rank11 - base.rank1_plain1)).round(1).to_dict())


def intervals():
    head('Figure 2 and Section 5.3: bootstrap intervals over phones')
    print(pd.read_csv(R / 'intervals.csv').round(3).to_string(index=False))
    print(pd.read_csv(R / 'intervals_groups.csv').T.to_string(header=False))


def checks():
    head('Section 5.3: accounts against devices of known identity (line-ups of ten)')
    print(pd.read_csv(R / 'groundtruth.csv').to_string(index=False))
    head('Section 5.3: if every account held two phones')
    d = pd.read_csv(R / 'label_noise.csv')
    print(d.round(3).to_string(index=False))
    recent = d.model.str.contains(RECENT)
    for label, g in (('from the iPhone 16 on', d[recent]), ('up to the iPhone 15 family', d[~recent])):
        print(label, g.drop(columns=['model', 'accounts', 'test_photos']).median().round(3).to_dict(),
              'median fall in rank 1:', round(float((g.rank1_one_phone - g.rank1_two_phones).median()), 3))
    head('Section 5.1: the pattern in HEIC files, at 12 megapixels')
    print(pd.read_csv(R / 'heic_check.csv').to_string(index=False))


def norm_ablation():
    head('Section 5.4: ablation of the per-fingerprint normalisation (median over models, %)')
    d = pd.read_csv(R / 'norm_ablation.csv')
    recent = d.model.str.contains(RECENT)
    for label, part in (('from the iPhone 16 on', d[recent]), ('up to the iPhone 15 family', d[~recent])):
        print(label)
        print((100 * part.groupby(['variant', 'cohort'], sort=False)[['rank1_one', 'rank1_five']].median()).round(1)
              .to_string())


def copies():
    head('Table 6: copies')
    d = pd.read_csv(R / 'resave.csv')
    for col in ('rank1_one', 'rank1_five'):
        t = d.pivot(index='variant', columns='model', values=col).reindex(d.variant.unique())
        t['median'] = t.median(axis=1)
        print(col)
        print((100 * t).round(1).to_string())
    new = d[d.far60.notna()]
    print('models with the shared pattern (' + ', '.join(new.model.unique()) + '), medians:')
    print((100 * new.groupby('variant', sort=False)[['rank1_one', 'rank1_five', 'far60']].median()).round(1).to_string())
    head('Section 5.5: copies of the test photo only, fingerprints from originals')
    one = pd.read_csv(R / 'copies_one_sided.csv')
    for col in ('rank1_one', 'far60'):
        print(col)
        print((100 * one.pivot(index='variant', columns='model', values=col).reindex(one.variant.unique())).round(1)
              .to_string())
    head('Section 5.5: the strangers test on resized photos')
    print(pd.read_csv(R / 'resize_pattern.csv').to_string(index=False))


def provenance():
    head('Appendix F: provenance signal')
    for name in ('authenticity', 'localization'):
        print(pd.read_csv(R / f'{name}.csv').to_string(index=False))
    print(pd.read_csv(R / 'forgery_strength.csv', header=None).to_string(index=False, header=False))
    head('Appendix F: the same check with the pattern of the large pool')
    for name in ('authenticity_pool', 'localization_pool'):
        print(pd.read_csv(R / f'{name}.csv').to_string(index=False))


if __name__ == '__main__':
    for block in (collection, strangers, pattern, denoisers, proraw, lineups, intervals, checks, big_pool, norm_ablation, loison, copies, provenance):
        block()
