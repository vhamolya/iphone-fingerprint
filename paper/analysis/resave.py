"""What do copies cost? The line-ups of lineups.py, repeated after re-saving every photo the same way.

Every fingerprint photo and every test photo of a model goes through one variant before anything is computed:

  original     the file as it is
  resize-70    side lengths scaled to 70% (Lanczos), saved as JPEG quality 95      also resize-50, resize-30
  jpeg-90      the full-size photo saved again as JPEG at that quality              also jpeg-95, jpeg-80, jpeg-70
  messenger    longest side 1600 pixels, JPEG quality 75: a copy of the kind a messenger sends

All JPEGs use 4:2:0 chroma subsampling. Pixels stay in stored order. The phones, photos and line-ups are those of
lineups.py (same seed), so 'original' repeats its plain score.

Run: uv run --group paper paper/analysis/resave.py "iPhone 13" ["iPhone 14 Pro" ...]
Writes paper/analysis/results/resave.csv (numbers only); appends to it model by model.
"""
import io
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy import fft as sfft

from common import DATA, RESULTS, SENSOR, WORK, fetch, fp, strict_originals
from lineups import SEED, pce_fast, plan

LINEUP, DRAWS = 15, 200
VARIANTS = {
    'original': None,
    'resize-70': dict(scale=0.7, quality=95), 'resize-50': dict(scale=0.5, quality=95),
    'resize-30': dict(scale=0.3, quality=95),
    'jpeg-95': dict(quality=95), 'jpeg-90': dict(quality=90), 'jpeg-80': dict(quality=80), 'jpeg-70': dict(quality=70),
    'messenger': dict(longest=1600, quality=75),
}


def copy_of(path, variant: str, shape) -> np.ndarray | None:
    """Grey levels of the photo after the variant, or None if the file is unusable."""
    try:
        img = Image.open(DATA / path)
        if img.size != (shape[1], shape[0]):
            return None
        v = VARIANTS[variant]
        if v is None:
            return np.asarray(img.convert('L'), np.float32)
        img = img.convert('RGB')
        scale = v.get('scale') or (v['longest'] / max(img.size) if 'longest' in v else None)
        if scale:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, 'JPEG', quality=v['quality'], subsampling=2)
        return np.asarray(Image.open(buf).convert('L'), np.float32)
    except Exception:
        return None


def _fingerprint(args):
    paths, variant, shape, out = args
    top = bottom = 0
    used = 0
    for p in paths:
        photo = copy_of(p, variant, shape)
        if photo is None:
            continue
        top = top + fp.noise(photo).astype(np.float64) * photo
        bottom = bottom + photo.astype(np.float64) ** 2
        used += 1
    if used:
        np.save(out, fp.clean_up((top / (bottom + 1)).astype(np.float32)))
    return used


def _score(args):
    path, variant, shape, files = args
    photo = copy_of(path, variant, shape)
    if photo is None:
        return None
    w = fp.zero_mean(fp.noise(photo))
    fw = sfft.rfft2(w - w.mean(), workers=1)
    return [pce_fast(w, photo * np.load(f, mmap_mode='r'), fw) if f.exists() else np.nan for f in files]


def rank1(scores: np.ndarray, true: np.ndarray, rng) -> tuple[float, float]:
    """Median rank-1 rate over random line-ups, from one test photo and from a phone's test photos together."""
    one, five = [], []
    n = scores.shape[1]
    for _ in range(DRAWS):
        lineup = rng.choice(n, size=min(LINEUP, n), replace=False)
        tests = np.flatnonzero(np.isin(true, lineup))
        where = {j: i for i, j in enumerate(lineup)}
        t = np.array([where[j] for j in true[tests]])
        sub = scores[np.ix_(tests, lineup)]
        one.append((sub.argmax(1) == t).mean())
        per_phone = pd.DataFrame(sub).groupby(t).mean()
        five.append((per_phone.to_numpy().argmax(1) == per_phone.index.to_numpy()).mean())
    return float(np.median(one)), float(np.median(five))


def run(model: str, pool, rows):
    s = strict_originals()
    mp, phones, _ = plan(s, model, np.random.default_rng([SEED, sum(map(ord, model))]))
    shape = SENSOR[mp]
    fetch([p for ph in phones for p in ph['fp'] + ph['test']], f'resave_{model.replace(" ", "_")}')
    folder = WORK / 'resave' / model.replace(' ', '_')
    for variant in VARIANTS:
        vdir = folder / variant
        vdir.mkdir(parents=True, exist_ok=True)
        files = [vdir / f'k{j}.npy' for j in range(len(phones))]
        used = list(pool.map(_fingerprint, [(ph['fp'], variant, shape, f) for ph, f in zip(phones, files)]))
        keep = [j for j, u in enumerate(used) if u]                     # phones with a usable fingerprint photo
        jobs = [(p, variant, shape, [files[j] for j in keep]) for j in keep for p in phones[j]['test']]
        true = np.array([i for i, j in enumerate(keep) for _ in phones[j]['test']])
        got = list(pool.map(_score, jobs))
        ok = [i for i, g in enumerate(got) if g is not None]
        scores, true = np.array([got[i] for i in ok]), true[ok]
        one, five = rank1(scores, true, np.random.default_rng([SEED, sum(map(ord, model))]))
        other = scores[true[:, None] != np.arange(scores.shape[1])[None, :]]      # pairs of different phones
        rows.append(dict(model=model, megapixels=mp, variant=variant, phones=len(keep), test_photos=len(ok),
                         rank1_one=round(one, 4), rank1_five=round(five, 4),
                         far60=round(float((other > 60).mean()), 4), other_median=round(float(np.nanmedian(other)), 2)))
        print(f'{model:<16} {variant:<10} {len(keep)} phones, {len(ok)} tests: {one:.1%} one photo, {five:.1%} five',
              flush=True)
        for f in files:
            f.unlink(missing_ok=True)
        pd.DataFrame(rows).to_csv(RESULTS / 'resave.csv', index=False)


if __name__ == '__main__':
    out = RESULTS / 'resave.csv'
    names = [a for a in sys.argv[1:] if not a.startswith('--')]
    rows = pd.read_csv(out).to_dict('records') if out.exists() else []
    rows = [r for r in rows if r['model'] not in names]
    with ProcessPoolExecutor(12) as pool:
        for name in names:
            run(name, pool, rows)
