"""Two descriptions of the shared pattern, from the strangers' patterns that lineups.py saved (s.npy, 24 MP models).

  pattern_across_models.csv   PCE between the cleaned strangers' patterns of every pair of models. The pools are
                              different photographers, so a high score means the models share the pattern.
  pattern_by_frequency.csv    Where in the spectrum two independent estimates of the pattern agree: the coherence
                              Re Σ A·conj(B) / sqrt(Σ|A|² Σ|B|²) in bands of radial frequency, for the pooled
                              16-family pattern against the pooled 17-family pattern, and for the iPhone 15 against
                              the 15 Pro as a control. Also each band's share of the pattern's energy.

Run after lineups.py and authenticity.py:  uv run --with pandas --with pyarrow paper/analysis/pattern_structure.py
"""
import itertools
import sys

import numpy as np
import pandas as pd
from scipy import fft as sfft

from authenticity import FAM16, FAM17, NEW, pooled
from common import RESULTS, WORK
from lineups import pce_fast

OLD = ['iPhone 15', 'iPhone 15 Pro']
LATER = ['iPhone 16 Plus', 'iPhone 18 Pro', 'iPhone 18 Pro Max']   # line-ups added later; not in the pooled pattern
BANDS = [0, 0.02, 0.05, 0.10, 0.18, 0.25, 0.35, 0.50, 0.75]      # cycles per pixel; 0.18 is a 2048-pixel copy's limit


def s_of(model: str) -> np.ndarray:
    return np.load(WORK / 'lineups' / model.replace(' ', '_') / 's.npy')


def across_models():
    models = OLD + NEW + LATER
    s = {m: s_of(m) for m in models}
    table = pd.DataFrame(np.nan, index=models, columns=models)
    for a, b in itertools.combinations(models, 2):
        table.loc[a, b] = table.loc[b, a] = round(pce_fast(s[a], s[b]), 1)
    table.to_csv(RESULTS / 'pattern_across_models.csv')
    print(table.round(0).to_string())


def by_frequency():
    pairs = {'16 family vs 17 family': (pooled(models=FAM16), pooled(models=FAM17)),
             'iPhone 15 vs 15 Pro': (s_of(OLD[0]), s_of(OLD[1]))}
    shape = next(iter(pairs.values()))[0].shape
    radius = np.hypot(*np.meshgrid(sfft.fftfreq(shape[0]), sfft.rfftfreq(shape[1]), indexing='ij'))
    rows = []
    for name, (a, b) in pairs.items():
        fa, fb = sfft.rfft2(a - a.mean()), sfft.rfft2(b - b.mean())
        cross, pa, pb = (fa * np.conj(fb)).real, np.abs(fa) ** 2, np.abs(fb) ** 2
        for lo, hi in zip(BANDS, BANDS[1:]):
            band = (radius >= lo) & (radius < hi)
            rows.append(dict(pair=name, band=f'{lo:.2f}-{hi:.2f}',
                             coherence=cross[band].sum() / np.sqrt(pa[band].sum() * pb[band].sum()),
                             share_of_agreement=cross[band].sum() / cross.sum(),
                             share_of_energy=(pa[band].sum() + pb[band].sum()) / (pa.sum() + pb.sum())))
        rows.append(dict(pair=name, band='all', coherence=cross.sum() / np.sqrt(pa.sum() * pb.sum()),
                         share_of_agreement=1.0, share_of_energy=1.0))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(RESULTS / 'pattern_by_frequency.csv', index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    across_models()
    if '--across-only' not in sys.argv:
        by_frequency()
