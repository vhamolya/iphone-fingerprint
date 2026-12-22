"""The strangers test of strangers_by_ios.py on every model, with all iOS versions of a model pooled.

For each model with at least MIN_OWNERS photographers at its default frame size: 2 × PER_GROUP photos from as many
photographers as possible, split by photographer into two groups, one cleaned fingerprint per group, and the PCE
between the two. The table reports the median of SPLITS random splits.

With --portrait it instead counts the portrait-mode photos among the photos of the first split (EXIF CustomRendered
= 8, read from the files), for the models from the iPhone 16 on and for the older ones.

Run: uv run --group paper paper/analysis/strangers_all.py [--dry-run | --fetch-only | --offline | --portrait]
Writes paper/analysis/results/strangers_all.csv, or portrait_share.csv with --portrait (numbers only).
"""
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from PIL import Image

from common import DATA, RESULTS, SENSOR, fetch, fingerprint, fp, strict_originals, usable_on_disk
from strangers_by_ios import MIN_OWNERS, SEED, SPLITS, halves, pool_of


def plan(s: pd.DataFrame):
    rng = np.random.default_rng(SEED + 1)
    ready = usable_on_disk(s)
    cells = []
    taken = pd.to_datetime(s.date_taken.astype(str).str[:10], errors='coerce', format='%Y-%m-%d')
    first_seen = taken.groupby(s.phone).quantile(0.02)                 # models in the order they appear
    for model in first_seen.sort_values().index:
        t = s[s.phone == model]
        mp = t.mp.mode()[0]
        t = t[t.mp == mp]
        if t.owner.nunique() < MIN_OWNERS:
            continue
        pool = pool_of(t, rng, ready)
        for split in range(SPLITS):
            a, b = halves(pool, rng)
            cells.append(dict(model=model, mp=int(mp), split=split, owners=pool.owner.nunique(), a=a, b=b))
    return cells


def portrait(cells):
    """Share of portrait-mode photos among the photos of the first split, by the EXIF CustomRendered tag."""
    count = {}
    for c in cells:
        if c['split']:
            continue
        group = 'iPhone 16 and later' if re.search(r'iPhone (16|17|18|Air)', c['model']) else 'older models'
        n = count.setdefault(group, dict(models=0, photos=0, portrait=0))
        n['models'] += 1
        for p in c['a'] + c['b']:
            try:
                tag = Image.open(DATA / p).getexif().get_ifd(0x8769).get(0xA401)
            except Exception:
                continue
            n['photos'] += 1
            n['portrait'] += tag == 8
    out = pd.DataFrame(count).T.rename_axis('group')
    out['share'] = (out.portrait / out.photos).round(4)
    out.to_csv(RESULTS / 'portrait_share.csv')
    print(out.to_string())


def main():
    s = strict_originals()
    cells = plan(s)
    paths = sorted({p for c in cells for p in c['a'] + c['b']})
    size = s.set_index('file_path').loc[paths].file_bytes.sum() / 1e9
    ready = usable_on_disk(s[s.file_path.isin(paths)])
    missing = [p for p in paths if p not in ready]
    print(f'{len({c["model"] for c in cells})} models, {len(paths)} photos, {size:.1f} GB, '
          f'{len(missing)} photos to download')
    if '--dry-run' in sys.argv:
        return
    if '--portrait' in sys.argv:
        return portrait(cells)
    fetch(paths, 'strangers_all')
    if '--fetch-only' in sys.argv:
        return
    rows = []
    with ProcessPoolExecutor(16) as pool:
        for c in cells:
            shape = SENSOR[c['mp']]
            ka, na = fingerprint(c['a'], shape, pool)
            kb, nb = fingerprint(c['b'], shape, pool)
            score = fp.pce(fp.clean_up(ka), fp.clean_up(kb))
            rows.append(dict(model=c['model'], megapixels=c['mp'], split=c['split'], photographers=c['owners'],
                             photos_a=na, photos_b=nb, pce=round(score, 1)))
            print(f"{c['model']:<28} split {c['split']}  {na}+{nb} photos  PCE {score:10.1f}", flush=True)
            pd.DataFrame(rows).to_csv(RESULTS / 'strangers_all.csv', index=False)
    table = pd.DataFrame(rows).groupby('model', sort=False).pce.agg(['median', 'min', 'max']).round(1)
    print('\n' + table.to_string())


if __name__ == '__main__':
    main()
