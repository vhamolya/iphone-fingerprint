"""Shared helpers for the paper's analyses on the camera-look iPhone collection.

The collection is private (research use only). Its photos, the lists of chosen photos and every per-phone
fingerprint stay under DATA and WORK, outside the repo. Only aggregate numbers go to paper/analysis/results/.
"""
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import fingerprint as fp  # noqa: E402

DATA = Path(os.environ.get('CAMERA_LOOK', Path.home() / 'Data/camera-look/iphone'))
WORK = DATA.parent / 'work'
RESULTS = Path(__file__).resolve().parent / 'results'
WORK.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

# Stored pixel sizes, in sensor order (height, width). The manifest's width and height follow the EXIF rotation,
# so both orientations of one size are the same stored frame.
SENSOR = {12: (3024, 4032), 24: (4284, 5712)}


def strict_originals() -> pd.DataFrame:
    """Unedited, main-camera, no-zoom, native-size originals, with the stored frame size and the day taken."""
    m = pd.read_csv(DATA / 'manifest.csv', low_memory=False)
    s = m[(m.strict == 1) & (m.file_kind == 'original')].copy()
    long_side = s[['file_width', 'file_height']].max(axis=1)
    short_side = s[['file_width', 'file_height']].min(axis=1)
    # Full 4:3 frames only: a 16:9 photo is a crop at an unknown offset, so its pixels do not line up with K.
    s['mp'] = np.where((long_side == 4032) & (short_side == 3024), 12,
                       np.where((long_side == 5712) & (short_side == 4284), 24, np.nan))
    s['day'] = s.date_taken.astype(str).str[:10]
    return s.dropna(subset=['mp', 'owner'])


def fetch(paths, name: str):
    """Download the given manifest file_paths that are not on disk yet, in one rsync call."""
    missing = [p for p in paths if not (DATA / p).exists()]
    if not missing:
        return
    listing = WORK / f'fetch_{name}.txt'
    listing.write_text('\n'.join(missing) + '\n')
    print(f'Fetching {len(missing)} photos ...', flush=True)
    # 0: done. 23/24: some files are listed in the manifest but absent on the server; the analyses skip them.
    # Anything else (255: the server dropped the connection) is retried; rsync resumes where it stopped.
    for attempt in range(20):
        done = subprocess.run(['rsync', '-a', '--partial', '--timeout=120', f'--files-from={listing}',
                               'camera-look:iphone/', f'{DATA}/'])
        if done.returncode in (0, 23, 24):
            break
        print(f'rsync exited with {done.returncode}; retry {attempt + 1}', flush=True)
        time.sleep(30)
    else:
        raise SystemExit('rsync kept failing')
    absent = [p for p in paths if not (DATA / p).exists()]
    if absent:
        print(f'{len(absent)} photos are not on the server and are skipped.', flush=True)


def _partial(args):
    """Brightness-weighted sums Σ W·I and Σ I² over a chunk of photos with the expected stored shape."""
    paths, shape = args
    top = np.zeros(shape, np.float64)
    bottom = np.zeros(shape, np.float64)
    used = 0
    for p in paths:
        try:
            photo = fp.load(DATA / p)
        except Exception:  # a truncated or unreadable file
            continue
        if photo.shape != shape:
            continue
        top += fp.noise(photo) * photo
        bottom += photo * photo
        used += 1
    return top, bottom, used


def fingerprint(paths, shape, pool: ProcessPoolExecutor, chunks: int = 16):
    """K̂ = Σ WᵢIᵢ / Σ Iᵢ² over the photos, computed in parallel. Returns (K̂, photos used)."""
    paths = list(paths)
    parts = [paths[i::chunks] for i in range(chunks) if paths[i::chunks]]
    top = bottom = 0
    used = 0
    for t, b, u in pool.map(_partial, [(c, shape) for c in parts]):
        top, bottom, used = top + t, bottom + b, used + u
    return (top / (bottom + 1)).astype(np.float32), used
