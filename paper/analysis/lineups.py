"""Line-ups, ΔsPCE and shared-pattern removal on one model at a time.

For each model: up to PHONES phones (a photographer with at least 10 photos on at least 2 days). Each phone gets a
fingerprint from FP photos and up to TEST test photos, taken on days the fingerprint does not use, so the scene of a
test photo cannot match through its edges. A pool of strangers (other photographers of the model) gives the shared
pattern S. Every test photo is scored against every phone's fingerprint twice:

  plain     PCE(W, I·K̂)                      the post's method, after the clean-up
  removed   PCE(W ⊥ I·S, I·(K̂ ⊥ S))          S projected out of the fingerprint and of the residual

ΔsPCE (Loison et al., 2026) is computed afterwards from the same scores, so evaluate.py can compare all four.

Run:  uv run --with pandas --with pyarrow paper/analysis/lineups.py "iPhone 16" ["iPhone 13" ...]
Writes WORK/lineups/<model>/scores.csv (private: phone indices only) and nothing to the repo.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft as sfft

from common import DATA, SENSOR, WORK, fetch, fingerprint, fp, strict_originals

PHONES = 25        # phones per model; line-ups of 15 are drawn from them in evaluate.py
FP = 5             # fingerprint photos per phone
TEST = 5           # test photos per phone, at most
STRANGERS = 100    # photos in the shared-pattern pool, one per photographer where possible
SEED = 2027


def pce_fast(w: np.ndarray, pattern: np.ndarray, fw=None, window: int = fp.PEAK) -> float:
    """fp.pce with real FFTs in float32. fw: rfft2 of w − mean(w), reused across candidates."""
    if fw is None:
        fw = sfft.rfft2(w - w.mean(), workers=1)
    c = sfft.irfft2(fw * np.conj(sfft.rfft2(pattern - pattern.mean(), workers=1)), s=w.shape, workers=1)
    near = np.r_[0:window // 2 + 1, -(window // 2):0]
    peak = c[0, 0]
    total = np.sum(c.astype(np.float64) ** 2) - np.sum(c[np.ix_(near, near)].astype(np.float64) ** 2)
    return float(np.sign(peak) * peak ** 2 / (total / (c.size - window * window)))


def project_out(x: np.ndarray, s: np.ndarray) -> np.ndarray:
    """x minus its least-squares share of s."""
    return x - s * (np.vdot(x.astype(np.float64), s) / np.vdot(s.astype(np.float64), s))


def split_days(g: pd.DataFrame, rng):
    """FP photos from some days, test photos from the other days."""
    days = list(g.day.unique())
    rng.shuffle(days)
    fp_days, count = [], 0
    for d in days:
        if count >= FP:
            break
        fp_days.append(d)
        count += (g.day == d).sum()
    a = g[g.day.isin(fp_days)].sample(frac=1, random_state=int(rng.integers(1 << 31)))
    b = g[~g.day.isin(fp_days)].sample(frac=1, random_state=int(rng.integers(1 << 31)))
    return list(a.file_path[:FP]), list(b.file_path[:TEST])


def plan(s: pd.DataFrame, model: str, rng):
    t = s[s.phone == model]
    mp = int(t.mp.mode()[0])
    t = t[t.mp == mp]
    o = t.groupby('owner').agg(n=('id', 'size'), d=('day', 'nunique'))
    ok = list(o[(o.n >= FP + 1) & (o.d >= 2)].index)
    rng.shuffle(ok)
    phones = []
    for owner in ok:
        f, test = split_days(t[t.owner == owner], rng)
        if len(f) == FP and test:
            phones.append(dict(fp=f, test=test))
        if len(phones) == PHONES:
            break
    rest = t[~t.owner.isin(ok)]        # strangers: never a candidate phone, nor a skipped one
    strangers = list(rest.groupby('owner').sample(1, random_state=int(rng.integers(1 << 31))).file_path)
    rng.shuffle(strangers)
    return mp, phones, strangers[:STRANGERS]


def _score(args):
    """Scores of one test photo against every candidate, plain and with S removed."""
    path, kdir, n = args
    ks = [np.load(kdir / f'k{j}.npy', mmap_mode='r') for j in range(n)]
    s = np.load(kdir / 's.npy')
    try:
        photo = fp.load(DATA / path)
    except Exception:  # absent on the server, truncated or unreadable
        return None
    if photo.shape != ks[0].shape:
        return None
    w = fp.zero_mean(fp.noise(photo))
    w_removed = project_out(w, photo * s)
    fw, fw_removed = sfft.rfft2(w - w.mean(), workers=1), sfft.rfft2(w_removed - w_removed.mean(), workers=1)
    plain, removed = [], []
    for k in ks:
        k = np.asarray(k)
        plain.append(pce_fast(w, photo * k, fw))
        removed.append(pce_fast(w_removed, photo * project_out(k, s), fw_removed))
    return plain, removed


def run(model: str):
    rng = np.random.default_rng([SEED, sum(map(ord, model))])
    s = strict_originals()
    mp, phones, strangers = plan(s, model, rng)
    shape = SENSOR[mp]
    kdir = WORK / 'lineups' / model.replace(' ', '_')
    kdir.mkdir(parents=True, exist_ok=True)
    paths = strangers + [p for ph in phones for p in ph['fp'] + ph['test']]
    size = s.set_index('file_path').loc[paths].file_bytes.sum() / 1e9
    print(f'{model}: {len(phones)} phones, {sum(len(p["test"]) for p in phones)} test photos, '
          f'{len(strangers)} strangers, {len(paths)} photos, {size:.1f} GB', flush=True)
    if '--dry-run' in sys.argv:
        return
    if '--offline' not in sys.argv:                 # use what is on disk; photos not there are skipped
        fetch(paths, f'lineups_{kdir.name}')
    if '--fetch-only' in sys.argv:
        return
    with ProcessPoolExecutor(16) as pool:
        k_s, used = fingerprint(strangers, shape, pool)
        np.save(kdir / 's.npy', fp.clean_up(k_s))
        for j, ph in enumerate(phones):
            k, _ = fingerprint(ph['fp'], shape, pool, chunks=FP)
            np.save(kdir / f'k{j}.npy', fp.clean_up(k))
        jobs = [(p, kdir, len(phones)) for ph in phones for p in ph['test']]
        owners = [j for j, ph in enumerate(phones) for _ in ph['test']]
        rows = []
        for (path, _, _), true, result in zip(jobs, owners, pool.map(_score, jobs)):
            if result is None:
                continue
            for j, (a, b) in enumerate(zip(*result)):
                rows.append(dict(test=len(rows) // len(phones), true=true, candidate=j, plain=a, removed=b))
    out = pd.DataFrame(rows)
    out.to_csv(kdir / 'scores.csv', index=False)
    print(f'{model}: {out.test.nunique()} test photos scored; strangers used {used}', flush=True)


if __name__ == '__main__':
    for name in [a for a in sys.argv[1:] if not a.startswith('--')]:
        run(name)
