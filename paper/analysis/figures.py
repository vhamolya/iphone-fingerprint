"""The paper's figure, drawn from the committed results (no photos needed).

  figures/strangers.pdf   Figure 1: the strangers test of strangers_all.py for every model, in order of release.

Run: uv run --group paper paper/analysis/figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parent / 'results'
FIGURES = Path(__file__).resolve().parents[1] / 'figures'

# Models in order of release; the strong shared pattern starts at FIRST_SHARED.
ORDER = ['6s', '6s Plus', 'SE', '7', '7 Plus', '8', '8 Plus', 'X', 'XR', 'XS', 'XS Max', '11', '11 Pro', '11 Pro Max',
         'SE (2nd generation)', '12', '12 mini', '12 Pro', '12 Pro Max', '13', '13 mini', '13 Pro', '13 Pro Max',
         'SE (3rd generation)', '14', '14 Plus', '14 Pro', '14 Pro Max', '15', '15 Plus', '15 Pro', '15 Pro Max',
         '16', '16 Plus', '16 Pro', '16 Pro Max', '16e', '17', '17 Pro', '17 Pro Max', 'Air', '17e', '18 Pro',
         '18 Pro Max']
FIRST_SHARED = '16'
THRESHOLD = 60
OLDER, RECENT, INK, MUTED = '#0072B2', '#D55E00', '#222222', '#777777'


def strangers():
    d = pd.read_csv(RESULTS / 'strangers_all.csv')
    d['name'] = d.model.str.replace('iPhone ', '', regex=False)
    t = d.groupby('name').pce.agg(['min', 'median', 'max']).reindex(ORDER)
    assert not t['median'].isna().any() and len(t) == d.name.nunique(), 'ORDER must list every model once'
    floor = 0.3                                    # the log axis starts here; lower values are drawn at the floor
    t = t.clip(lower=floor)
    split = ORDER.index(FIRST_SHARED)
    plt.rcParams.update({'font.size': 7, 'font.family': 'serif', 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(7.0, 1.7))
    for part, colour, marker in ((slice(0, split), OLDER, 'o'), (slice(split, None), RECENT, 's')):
        x = range(len(t))[part]
        ax.vlines(x, t['min'][part], t['max'][part], color=colour, lw=1)
        ax.plot(x, t['median'][part], marker, color=colour, ms=3.5, mec='white', mew=0.4)
    ax.axhline(THRESHOLD, color=MUTED, lw=0.6, ls=(0, (4, 3)))
    ax.text(-0.6, THRESHOLD * 1.25, 'threshold of 60', color=MUTED, va='bottom', ha='left')
    ax.axvline(split - 0.5, color=MUTED, lw=0.6)
    ax.text(split - 0.9, 3e4, 'up to the iPhone 15 family', color=INK, ha='right', va='top')
    ax.text(split - 0.1, 0.45, 'iPhone 16 and later', color=INK, ha='left', va='bottom')
    ax.set_yscale('log')
    ax.set_ylim(floor, 4e4)
    ax.set_xlim(-1, len(t))
    ax.set_xticks(range(len(t)))
    ax.set_xticklabels([n.replace(' generation', ' gen.') for n in t.index], rotation=60, ha='right',
                       rotation_mode='anchor')
    ax.set_ylabel('PCE between two\ngroups of strangers')
    ax.grid(axis='y', color='#dddddd', lw=0.4)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, colors=INK)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / 'strangers.pdf', bbox_inches='tight', pad_inches=0.02)
    print(f'wrote {FIGURES / "strangers.pdf"}')


if __name__ == '__main__':
    strangers()
