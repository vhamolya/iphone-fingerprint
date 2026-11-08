"""The paper's figures, as vector PDFs in paper/figures/. Run: uv run paper/make_figures.py

They plot the values in paper/results.py, which come from the post's tables.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from results import LINEUPS, RESAVE, RESAVE_ORIGINAL, STRANGERS  # noqa: E402

OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)
for font in (HERE.parent / 'experiments' / 'fonts').glob('*.ttf'):
    font_manager.fontManager.addfont(str(font))

# One column of ACM sigconf is 3.33 in wide.
COLUMN = 3.33
INK, GREY, GRID = '#18181b', '#52525b', '#e4e4e7'
ERA = {'old': '#2a78d6', '15': '#1baf7a', 'new': '#eb6834'}   # validated categorical slots 1, 3, 2
plt.rcParams.update({
    'font.family': 'Inter', 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'axes.edgecolor': GREY, 'axes.linewidth': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.color': GREY, 'ytick.color': INK, 'xtick.major.width': 0.6, 'ytick.major.size': 0,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'legend.fontsize': 6.5, 'legend.frameon': False,
    'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})


def era(model: str) -> str:
    if any(model.startswith(f'iPhone {n}') for n in ('16', '17', '18')) or model == 'iPhone Air':
        return 'new'
    return '15' if model.startswith('iPhone 15') else 'old'


def lineups():
    fig, ax = plt.subplots(figsize=(COLUMN, 4.1))
    for i, (model, one, low, high, five) in enumerate(LINEUPS):
        colour = ERA[era(model)]
        ax.plot([low, high], [i, i], color=colour, lw=1.2, alpha=0.45, solid_capstyle='round')
        ax.scatter(one, i, s=16, color=colour, zorder=3, linewidths=0)
        if five is not None:
            ax.scatter(five, i, s=16, facecolors='white', edgecolors=colour, linewidths=0.9, zorder=3)
    ax.axvline(100 / 15, color=GREY, ls=(0, (2, 2)), lw=0.7)
    ax.text(100 / 15 + 1.2, 16.0, 'chance 6.7%', color=GREY, fontsize=6, va='center')
    ax.set_yticks(range(len(LINEUPS)), [row[0].removeprefix('iPhone ') for row in LINEUPS])
    ax.set_ylim(len(LINEUPS) - 0.4, -0.6)
    ax.set_xlim(0, 101)
    ax.set_xlabel('Right phone ranked first among 15 (%)')
    ax.grid(axis='x')
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker='o', ls='', color=ERA[k], markersize=4, label=label)
               for k, label in (('old', 'iPhone 5s to 14 Pro'), ('15', 'iPhone 15 family'),
                                ('new', 'iPhone 16 and later'))]
    handles += [plt.Line2D([], [], marker='o', ls='', color=GREY, markersize=4, label='1 test photo (95% CI)'),
                plt.Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor=GREY,
                           markersize=4, label='5 test photos')]
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.2,
              columnspacing=0.8, borderaxespad=0.2)
    fig.savefig(OUT / 'lineups.pdf')


def strangers():
    fig, ax = plt.subplots(figsize=(COLUMN, 4.3))
    for i, (model, pce) in enumerate(STRANGERS):
        colour = ERA[era(model)]
        value = max(pce, 0.5)   # 0 cannot sit on a log axis; it is drawn at 0.5 and labelled
        ax.plot([0.5, value], [i, i], color=colour, lw=0.8, alpha=0.35)
        ax.scatter(value, i, s=14, color=colour, zorder=3, linewidths=0)
    ax.axvline(60, color=GREY, ls=(0, (2, 2)), lw=0.7)
    ax.text(66, 21.5, 'usual threshold, 60', color=GREY, fontsize=6, va='center')
    ax.set_xscale('log')
    ax.set_xlim(0.5, 1.5e5)
    ax.set_xticks([1, 10, 100, 1e3, 1e4, 1e5], ['1', '10', '100', '1,000', '10,000', '100,000'])
    ax.set_yticks(range(len(STRANGERS)), [m.removeprefix('iPhone ') for m, _ in STRANGERS])
    ax.set_ylim(len(STRANGERS) - 0.4, -0.6)
    ax.set_xlabel('PCE between two groups of strangers (log scale)')
    ax.grid(axis='x')
    ax.set_axisbelow(True)
    fig.savefig(OUT / 'strangers.pdf')


def resave():
    fig, ax = plt.subplots(figsize=(COLUMN, 1.35))
    labels = ['original'] + [f'{kind} {level}' for kind, level, _ in RESAVE]
    values = [RESAVE_ORIGINAL] + [v for *_, v in RESAVE]
    xs = range(len(values))
    ax.plot(xs, values, ls='', marker='o', markersize=4, color=ERA['old'])
    for x, v in zip(xs, values):
        ax.text(x, v + 2.2, f'{v}', ha='center', fontsize=6, color=INK)
    ax.axhline(RESAVE_ORIGINAL, color=GREY, ls=(0, (2, 2)), lw=0.7)
    ax.set_xticks(list(xs), [lab.replace(' ', '\n', 1) for lab in labels], fontsize=6)
    ax.tick_params(axis='x', length=0, colors=INK)
    ax.set_ylim(50, 90)
    ax.set_yticks([50, 60, 70, 80, 90])
    ax.tick_params(axis='y', colors=GREY, length=2)
    ax.set_ylabel('Ranked first (%)')
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    fig.savefig(OUT / 'resave.pdf')


if __name__ == '__main__':
    lineups()
    strangers()
    resave()
    print(f'Saved {", ".join(sorted(p.name for p in OUT.glob("*.pdf")))} to {OUT}')
