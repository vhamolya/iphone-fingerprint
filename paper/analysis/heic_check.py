"""Is the shared pattern in the HEIF files that an iPhone writes by default, or only in JPEGs?

Nearly every photo of the collection is a JPEG. The exception among recent models is one iPhone 16 of the SDNP data
set, with 20 photos stored as HEIC at 12 megapixels. The check, at 12 megapixels:

  pattern     the cleaned fingerprint of JPEG strangers: one 12-megapixel photo each from photographers of the four
              iPhone 16-family models
  halves      the PCE between the fingerprints of two disjoint halves of those strangers (is there a shared pattern
              at 12 megapixels at all?)
  scores      the PCE of single photos against the pattern: the 20 HEIC photos; JPEG photos of iPhone 16-family
              strangers who are not in the pattern; and JPEG photos of the iPhone 14, which has no strong pattern

A HEIC file stores its rotation as a transform that the decoder applies, so a HEIC photo is tried in every
orientation that fits the frame and the highest score is kept; the JPEG photos get the same two tries (as stored
and turned by 180 degrees), so that the comparison is fair.

Run (needs a HEIC reader):
  uv run --group paper --with pillow-heif paper/analysis/heic_check.py
Writes paper/analysis/results/heic_check.csv (numbers only).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

from common import DATA, RESULTS, WORK, _partial, fetch, fp, strict_originals

SHAPE = (3024, 4032)
FAMILY = ['iPhone 16', 'iPhone 16 Plus', 'iPhone 16 Pro', 'iPhone 16 Pro Max']
POOL, HELD_OUT, SEED = 200, 40, 7
OUT = WORK / 'heic_check'


def _score(path):
    """The highest PCE of one photo against the pattern over the orientations that fit the frame."""
    import pillow_heif
    pillow_heif.register_heif_opener()
    try:
        photo = np.asarray(Image.open(DATA / path).convert('L'), np.float32)
    except Exception:
        return None
    if photo.shape == SHAPE:
        turns = (photo, photo[::-1, ::-1])
    elif photo.shape == SHAPE[::-1]:
        turns = (np.rot90(photo), np.rot90(photo, 3))
    else:
        return None
    s = np.load(OUT / 's.npy')
    best = -np.inf
    for x in turns:
        x = np.ascontiguousarray(x)
        best = max(best, fp.pce(fp.zero_mean(fp.noise(x)), x * s))
    return float(best)


def fingerprint(paths, pool) -> np.ndarray:
    top = bottom = 0
    for a, b, _ in pool.map(_partial, [(paths[i:i + 5], SHAPE) for i in range(0, len(paths), 5)]):
        top, bottom = top + a, bottom + b
    return fp.clean_up((top / (bottom + 1)).astype(np.float32))


def main():
    OUT.mkdir(exist_ok=True)
    s = strict_originals()
    twelve = s[(s.mp == 12) & (s.file_height == SHAPE[0]) & (s.file_width == SHAPE[1])
               & s.file_format.isin(['jpg', 'jpeg'])]
    rng = np.random.default_rng(SEED)
    one_each = twelve[twelve.phone.isin(FAMILY)].groupby('owner').sample(1, random_state=SEED)
    one_each = one_each.iloc[rng.permutation(len(one_each))]
    pattern, held_out = list(one_each.file_path[:POOL]), list(one_each.file_path[POOL:POOL + HELD_OUT])
    older = list(twelve[twelve.phone == 'iPhone 14'].groupby('owner').sample(1, random_state=SEED)
                 .file_path[:HELD_OUT])
    heic = list(s[(s.dataset == 'sdnp') & (s.phone == 'iPhone 16') & (s.file_format == 'heic')].file_path)
    fetch(pattern + held_out + older + heic, 'heic_check')
    pattern = [p for p in pattern if (DATA / p).exists()]
    with ProcessPoolExecutor(12) as pool:
        half = len(pattern) // 2
        a, b = fingerprint(pattern[:half], pool), fingerprint(pattern[half:], pool)
        halves = fp.pce(a, b)
        np.save(OUT / 's.npy', fingerprint(pattern, pool))
        rows = [dict(photos='two halves of the JPEG strangers (fingerprint against fingerprint)', n=len(pattern),
                     median=round(float(halves), 1))]
        for label, paths in (('HEIC, one iPhone 16', heic), ('JPEG, iPhone 16-family strangers', held_out),
                             ('JPEG, iPhone 14 strangers', older)):
            x = np.array([v for v in pool.map(_score, paths) if v is not None])
            rows.append(dict(photos=label, n=len(x), median=round(float(np.median(x)), 1),
                             q25=round(float(np.quantile(x, 0.25)), 1), q75=round(float(np.quantile(x, 0.75)), 1),
                             min=round(float(x.min()), 1), max=round(float(x.max()), 1),
                             above60=round(float((x > 60).mean()), 3)))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / 'heic_check.csv', index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
