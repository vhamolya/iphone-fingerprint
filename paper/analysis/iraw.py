"""Is the shared pattern in Apple ProRAW? Tests on the public iRAW data set (Khan et al., 2026).

iRAW holds Apple ProRAW (linear DNG, three channels, 16 bits) from five iPhones. Four of them have main-camera frames
at 8064 × 6048 pixels and 24 mm: three iPhone 17 Pro Max (devices H, K, R) and one iPhone 16 Pro Max (N). ProRAW is
not sensor RAW: Apple's multi-frame fusion and demosaicing are already applied. Tone mapping, sharpening and noise
shaping of the finished HEIC, and the resampling to 24 megapixels, are not.

A frame is read as linear luminance, 0.299 R + 0.587 G + 0.114 B, and mapped to 0-255 with a plain 1/2.2 gamma, so
that the denoiser's noise level means what it means for a finished photo. Nothing else is done to it.

  halves      Each phone's flat-field ("Clear") frames are split at random into two groups of PER_HALF, each group
              makes a cleaned fingerprint, and all pairs of the eight fingerprints are scored. If ProRAW carried the
              pattern that finished photos of different iPhone 17 Pro Max phones share, H, K and R would match.
  scenes      Each scene ("Detailed") frame is scored against the four phones' fingerprints from all their
              flat-field frames: how often does the right phone rank first, and how do other phones score?

Run: uv run --with pandas --with pyarrow --with rawpy --with exifread paper/analysis/iraw.py [halves] [scenes]
Writes paper/analysis/results/iraw_halves.csv and iraw_scenes.csv (numbers only).
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import fft as sfft

from common import DATA, RESULTS, WORK, fp
from lineups import pce_fast

IRAW = DATA / 'iraw'
SHAPE = (6048, 8064)
PER_HALF = 16
SPLITS = 3
SEED = 2027
OUT = WORK / 'iraw'


def frames(kind: str) -> dict[str, list]:
    """Main-camera frames at 24 mm and the full 48 MP size, per device letter."""
    import exifread
    found = {}
    for folder in sorted(IRAW.glob(f'Device */Main/{kind}')):
        device = folder.parts[-3]
        letter, model = device.split()[1], device.split(' - ')[1]
        keep = []
        for p in sorted(folder.glob('*.DNG')):
            t = exifread.process_file(open(p, 'rb'), details=False)
            size = (str(t.get('EXIF ExifImageLength')), str(t.get('EXIF ExifImageWidth')))
            if str(t.get('EXIF FocalLengthIn35mmFilm')) == '24' and size == (str(SHAPE[0]), str(SHAPE[1])):
                keep.append(p)
        if keep:
            found[f'{letter} ({model})'] = keep
    return found


def load(path) -> np.ndarray:
    import rawpy
    x = rawpy.imread(str(path)).raw_image_visible[..., :3].astype(np.float32)
    y = (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2]) / 65535
    return 255 * y ** (1 / 2.2)


def _sums(paths):
    top = np.zeros(SHAPE, np.float64)
    bottom = np.zeros(SHAPE, np.float64)
    for p in paths:
        photo = load(p)
        top += fp.noise(photo) * photo
        bottom += photo * photo
    return top, bottom


def fingerprint(paths, pool, out, chunks=6):
    parts = [paths[i::chunks] for i in range(chunks) if paths[i::chunks]]
    top = bottom = 0
    for t, b in pool.map(_sums, parts):
        top, bottom = top + t, bottom + b
    np.save(out, fp.clean_up((top / (bottom + 1)).astype(np.float32)))


def _pair(args):
    a, b = args
    return pce_fast(np.load(a), np.load(b))


def halves(pool):
    clear = frames('Clear')
    for d, f in clear.items():
        print(f'{d}: {len(f)} flat-field frames', flush=True)
    rows = []
    for split in range(SPLITS):
        rng = np.random.default_rng([SEED, split])
        files = {}
        for d, f in clear.items():
            order = [f[i] for i in rng.permutation(len(f))]
            for half in (0, 1):
                files[d, half] = OUT / f'half_{d[0]}{half}.npy'
                fingerprint(order[half * PER_HALF:(half + 1) * PER_HALF], pool, files[d, half])
        keys = list(files)
        pairs = [(a, b) for i, a in enumerate(keys) for b in keys[i + 1:]]
        for (a, b), v in zip(pairs, pool.map(_pair, [(files[a], files[b]) for a, b in pairs])):
            kind = ('same phone' if a[0] == b[0] else
                    'different phones, same model' if a[0].split('(')[1] == b[0].split('(')[1] else 'different models')
            rows.append(dict(split=split, a=a[0], b=b[0], kind=kind, pce=round(v, 1)))
            print(f'split {split}  {a[0]:<24} {b[0]:<24} {kind:<30} {v:12.1f}', flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / 'iraw_halves.csv', index=False)
    print(out.groupby('kind').pce.agg(['size', 'min', 'median', 'max']).round(1).to_string())


def _scene(args):
    path, files = args
    try:
        photo = load(path)
    except Exception:
        return None
    w = fp.zero_mean(fp.noise(photo))
    fw = sfft.rfft2(w - w.mean(), workers=1)
    return [pce_fast(w, photo * np.load(f, mmap_mode='r'), fw) for f in files]


def scenes(pool):
    clear, detailed = frames('Clear'), frames('Detailed')
    devices = list(clear)
    files = [OUT / f'all_{d[0]}.npy' for d in devices]
    for d, f in zip(devices, files):
        if not f.exists():
            fingerprint(clear[d], pool, f)
    jobs = [(p, files) for d in devices for p in detailed.get(d, [])]
    true = [i for i, d in enumerate(devices) for _ in detailed.get(d, [])]
    rows = []
    for t, got in zip(true, pool.map(_scene, jobs)):
        if got is None:
            continue
        others = [v for i, v in enumerate(got) if i != t]
        rows.append(dict(device=devices[t], pce_own=round(got[t], 1), pce_best_other=round(max(others), 1),
                         first=int(np.argmax(got) == t)))
    out = pd.DataFrame(rows)
    table = out.groupby('device').agg(scenes=('first', 'size'), ranked_first=('first', 'sum'),
                                      median_own=('pce_own', 'median'), min_own=('pce_own', 'min'),
                                      median_best_other=('pce_best_other', 'median'),
                                      max_other=('pce_best_other', 'max')).round(1)
    table['flat_field_frames'] = [len(clear[d]) for d in table.index]
    table.to_csv(RESULTS / 'iraw_scenes.csv')
    print(table.to_string())
    print(f'ranked first: {out["first"].sum()} of {len(out)}; other phones above 60: '
          f'{(out.pce_best_other > 60).sum()} of {len(out)}')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    todo = [a for a in sys.argv[1:] if a in ('halves', 'scenes')] or ['halves', 'scenes']
    with ProcessPoolExecutor(6) as pool:
        for name in todo:
            {'halves': halves, 'scenes': scenes}[name](pool)
