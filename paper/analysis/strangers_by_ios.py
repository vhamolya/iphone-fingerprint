"""Is the shared pattern a property of the hardware or of iOS?

For each model and iOS major version, split the photographers into two disjoint groups of strangers, build one
fingerprint per group from PER_GROUP photos, clean both up, and score them against each other with PCE. If the
pattern comes with an iOS release, older models should show it on that release too. If it comes with the
iPhone 16 hardware, they should not.

Run: uv run --with pandas --with pyarrow paper/analysis/strangers_by_ios.py [--dry-run | --offline]
Writes paper/analysis/results/strangers_by_ios.csv (numbers only).
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import DATA, RESULTS, SENSOR, WORK, fetch, fingerprint, fp, strict_originals, usable_on_disk

MODELS = ['iPhone 12', 'iPhone 13', 'iPhone 14', 'iPhone 14 Pro', 'iPhone 15', 'iPhone 15 Pro', 'iPhone 15 Pro Max',
          'iPhone 16', 'iPhone 16 Pro', 'iPhone 16 Pro Max', 'iPhone 16e', 'iPhone 17', 'iPhone 17 Pro Max']
PER_GROUP = 40       # photos per group of strangers
MIN_OWNERS = 60      # skip a cell with fewer photographers
SPLITS = 3           # splits of one cell's photographers into two groups; the table reports their median
SEED = 2027


def pool_of(c: pd.DataFrame, rng, ready: set[str]) -> pd.DataFrame:
    """2 × PER_GROUP photos of one cell, from as many photographers as possible: one each in turn."""
    # Random order, except that usable photos already on disk come first: the choice is random either way, and this
    # saves downloading a new random set after a change of plan. pop() takes from the end of each list.
    by_owner = {o: sorted(g.sample(frac=1, random_state=int(rng.integers(1 << 31))).file_path,
                          key=lambda p: p in ready)
                for o, g in c.groupby('owner')}
    order = list(by_owner)
    rng.shuffle(order)
    order.sort(key=lambda o: by_owner[o][-1] not in ready)
    chosen = []
    while len(chosen) < 2 * PER_GROUP and any(by_owner.values()):
        for o in order:
            if by_owner[o] and len(chosen) < 2 * PER_GROUP:
                chosen.append((o, by_owner[o].pop()))
    return pd.DataFrame(chosen, columns=['owner', 'file_path'])


def halves(pool: pd.DataFrame, rng) -> tuple[list[str], list[str]]:
    """Split the pool by photographer into two groups of about PER_GROUP photos; no photographer is in both."""
    owners = list(pool.owner.unique())
    rng.shuffle(owners)
    a, count = set(), 0
    for o in owners:
        if count >= len(pool) / 2:
            break
        a.add(o)
        count += (pool.owner == o).sum()
    side = pool.owner.isin(a)
    return list(pool.file_path[side]), list(pool.file_path[~side])


def plan(s: pd.DataFrame):
    rng = np.random.default_rng(SEED)
    ready = usable_on_disk(s)
    cells = []
    for model in MODELS:
        t = s[s.phone == model]
        mp = t.mp.mode()[0]          # the model's default frame size
        t = t[t.mp == mp]
        for ios, c in t.groupby('ios_major'):
            if c.owner.nunique() < MIN_OWNERS:
                continue
            pool = pool_of(c, rng, ready)
            for split in range(SPLITS):
                a, b = halves(pool, rng)
                cells.append(dict(model=model, ios=int(ios), mp=int(mp), split=split,
                                  owners=pool.owner.nunique(), a=a, b=b))
    return cells


def main():
    s = strict_originals()
    cells = plan(s)
    paths = sorted({p for c in cells for p in c['a'] + c['b']})
    size = s.set_index('file_path').loc[paths].file_bytes.sum() / 1e9
    print(f'{len(cells)} splits in {len({(c["model"], c["ios"]) for c in cells})} cells, '
          f'{len(paths)} photos, {size:.1f} GB')
    if '--dry-run' in sys.argv:
        return
    pd.Series(paths).to_csv(WORK / 'strangers_by_ios_photos.csv', index=False, header=False)   # private
    if '--offline' in sys.argv:
        # Use only what is on disk: keep cells whose photos are at least 95% present.
        cells = [c for c in cells if sum((DATA / p).exists() for p in c['a'] + c['b']) >= 0.95 * 2 * PER_GROUP]
        print(f'Offline: {len(cells)} splits have their photos on disk.')
    else:
        fetch(paths, 'strangers_by_ios')
    rows = []
    with ProcessPoolExecutor(16) as pool:
        for c in cells:
            shape = SENSOR[c['mp']]
            ka, na = fingerprint(c['a'], shape, pool)
            kb, nb = fingerprint(c['b'], shape, pool)
            score = fp.pce(fp.clean_up(ka), fp.clean_up(kb))
            rows.append(dict(model=c['model'], ios_major=c['ios'], megapixels=c['mp'], split=c['split'],
                             photographers=c['owners'], photos_a=na, photos_b=nb, pce=round(score, 1)))
            print(f"{c['model']:<18} iOS {c['ios']:>2}  split {c['split']}  {na}+{nb} photos  PCE {score:10.1f}",
                  flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / 'strangers_by_ios.csv', index=False)
    table = out.groupby(['model', 'ios_major'], sort=False).pce.agg(['median', 'min', 'max']).round(1)
    print('\n' + table.to_string())


if __name__ == '__main__':
    main()
