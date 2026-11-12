"""Does one photo carry the iPhone 16-and-later processing pattern? A check on where a photo came from.

The strangers' patterns of the iPhone 16 and 17 families match one another (PCE in the thousands), so one pooled
pattern P stands for the whole generation. Each image is scored once, PCE(W, I·P), at the 24 MP frame size:

  real-16+     held-out test photos of lineups.py (never in a strangers' pool); P leaves out the photo's own model
  real-15      iPhone 15 family originals: the same frame size, from before the pattern
  flux-*       FLUX 3 Image Klein images from flux_make.py, one folder per set under WORK/flux/

Run after lineups.py:  uv run --with pandas --with pyarrow paper/analysis/authenticity.py
Writes paper/analysis/results/authenticity.csv (numbers only) and WORK/authenticity_scores.csv (private).
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import DATA, RESULTS, SENSOR, WORK, fp, strict_originals
from evaluate import auc
from lineups import pce_fast, plan, SEED

NEW = ['iPhone 16', 'iPhone 16 Pro', 'iPhone 16 Pro Max', 'iPhone 16e', 'iPhone 17', 'iPhone 17 Pro',
       'iPhone 17 Pro Max', 'iPhone Air', 'iPhone 17e']
OLD = ['iPhone 15', 'iPhone 15 Plus', 'iPhone 15 Pro', 'iPhone 15 Pro Max']
SHAPE = SENSOR[24]
PER_OLD_MODEL = 40
THRESHOLDS = (60, 200, 500, 1000)


FAM16, FAM17 = NEW[:4], NEW[4:]     # the forger's source of the pattern, and the defender's for forged images
BLOCK = 128                          # block size of the localization map


def pooled(exclude: str | None = None, models=NEW) -> np.ndarray:
    """Mean of the models' cleaned strangers' patterns, each scaled to unit norm."""
    total = np.zeros(SHAPE, np.float64)
    for m in models:
        if m == exclude:
            continue
        s = np.load(WORK / 'lineups' / m.replace(' ', '_') / 's.npy').astype(np.float64)
        total += s / np.linalg.norm(s)
    return total.astype(np.float32)


def _score(args):
    path, pattern_file = args
    try:
        photo = fp.load(path)
    except Exception:
        return None
    if photo.shape != SHAPE:
        return None
    w = fp.zero_mean(fp.noise(photo))
    return pce_fast(w, photo * np.load(pattern_file, mmap_mode='r'))


def real_sets(s: pd.DataFrame):
    """(set, model, path) for real photos already on disk."""
    rows = []
    for m in NEW:
        _, phones, _ = plan(s, m, np.random.default_rng([SEED, sum(map(ord, m))]))
        rows += [('real-16+', m, DATA / p) for ph in phones for p in ph['test'] if (DATA / p).exists()]
    rng = np.random.default_rng(SEED)
    old = s[s.phone.isin(OLD) & (s.mp == 24)]
    for m, g in old.groupby('phone'):
        on_disk = [p for p in g.file_path if (DATA / p).exists()]
        for p in rng.permutation(on_disk)[:PER_OLD_MODEL]:
            rows.append(('real-15', m, DATA / p))
    return rows


def flux_sets():
    rows = []
    for folder in sorted((WORK / 'flux').glob('*/')):
        rows += [(f'flux-{folder.name}', '', p) for p in sorted(folder.glob('*.jpg'))]
    return rows


def _strength(args):
    """Least-squares c in W ≈ c·I·P for one photo."""
    path, pattern_file = args
    photo = fp.load(path)
    if photo.shape != SHAPE:
        return None
    w = fp.zero_mean(fp.noise(photo)).astype(np.float64)
    x = (photo * np.load(pattern_file)).astype(np.float64)
    return float(np.vdot(w, x) / np.vdot(x, x))


def _forged(rgb: np.ndarray, p: np.ndarray, alpha: float) -> np.ndarray:
    """I·(1 + α·P) in every colour channel, back to 8 bits, then JPEG quality 92 like the fakes, decoded to grey."""
    import io
    from PIL import Image
    out = np.clip(rgb * (1 + alpha * p[..., None]), 0, 255).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, 'JPEG', quality=92, subsampling=2)
    return buf


def _forge_score(args):
    """PCE of one fake forged at strength α, against the defender's pattern."""
    from PIL import Image
    path, alpha, forger_file, defender_file = args
    rgb = np.asarray(Image.open(path).convert('RGB'), np.float32)
    buf = _forged(rgb, np.load(forger_file), alpha)
    photo = np.asarray(Image.open(buf).convert('L'), np.float32)
    w = fp.zero_mean(fp.noise(photo))
    return pce_fast(w, photo * np.load(defender_file, mmap_mode='r'))


CALIBRATION = 6       # fakes used to choose the forger's strength; they are left out of the forged set


def forge(s: pd.DataFrame, pool: ProcessPoolExecutor, defender_file) -> dict:
    """A forger who knows the attack: estimate P from iPhone 16-family strangers and add it to the FLUX fakes,
    I ← I·(1 + α·P), saved as JPEG like the fakes. The strength α is the one that makes CALIBRATION fakes score like
    real 16-family photos against the defender's pattern (median PCE). That uses the defender's pattern, so it is the
    forger's best case. The defender's pattern comes from the 17 family only: the two patterns share no photo.

    A least-squares strength from W ≈ c·I·P is far too small: P is a noisy estimate (so c shrinks towards 0) and the
    denoiser keeps only part of the pattern; at that strength the added pattern is below one grey level."""
    from PIL import Image
    src = sorted((WORK / 'flux' / 't2i').glob('*.jpg'))
    if not src:
        return {}
    out = WORK / 'flux' / 'forged'
    out.mkdir(exist_ok=True)
    forger = WORK / 'pattern_pool_16family.npy'
    np.save(forger, pooled(models=FAM16))
    reals = [p for k, m, p in real_sets(s) if k == 'real-16+' and m in FAM16][:60]
    target = float(np.median([v for v in pool.map(_score, [(p, defender_file) for p in reals]) if v is not None]))
    c = float(np.median([v for v in pool.map(_strength, [(p, forger) for p in reals]) if v is not None]))
    calib = src[:CALIBRATION]
    grid = c * 10 ** np.arange(0, 4.01, 0.5)
    jobs = [(f, a, forger, defender_file) for a in grid for f in calib]
    scores = np.array(list(pool.map(_forge_score, jobs))).reshape(len(grid), len(calib))
    medians = np.median(scores, 1)
    for a, m in zip(grid, medians):
        print(f'  strength {a:10.4g} ({a / c:7.1f} × least squares): median PCE {m:9.1f}', flush=True)
    # The score rises with α up to a peak, then falls as clipping at 0 and 255 eats the pattern. Keep to the rising
    # part, find the step where the median crosses the target, and refine inside it.
    rising = grid[:int(np.argmax(medians)) + 1], medians[:int(np.argmax(medians)) + 1]
    k = int(np.searchsorted(rising[1], target))
    lo, hi = rising[0][max(k - 1, 0)], rising[0][min(k, len(rising[0]) - 1)]
    fine = np.geomspace(lo, hi, 9)
    jobs = [(f, a, forger, defender_file) for a in fine for f in calib]
    fine_medians = np.median(np.array(list(pool.map(_forge_score, jobs))).reshape(len(fine), len(calib)), 1)
    for a, m in zip(fine, fine_medians):
        print(f'  strength {a:10.4g} ({a / c:7.1f} × least squares): median PCE {m:9.1f}', flush=True)
    alpha = float(fine[np.argmin(np.abs(np.log(np.maximum(fine_medians, 1e-3)) - np.log(target)))])
    p = np.load(forger)
    for f in src[CALIBRATION:]:
        rgb = np.asarray(Image.open(f).convert('RGB'), np.float32)
        if rgb.shape[:2] != SHAPE:
            continue
        (out / f.name).write_bytes(_forged(rgb, p, alpha).getvalue())
    print(f'forged {len(src) - CALIBRATION} fakes at strength {alpha:.4g} ({alpha / c:.0f} × least squares); '
          f'target median PCE {target:.0f}', flush=True)
    return dict(least_squares=c, strength=alpha, target_median=target)


def _block_map(args):
    """Correlation of W with I·P in BLOCK × BLOCK blocks, and the share of each block inside the edit mask."""
    from PIL import Image
    path, mask_path, pattern_file = args
    photo = fp.load(path)
    if photo.shape != SHAPE:
        return None
    w = fp.zero_mean(fp.noise(photo))
    x = photo * np.load(pattern_file, mmap_mode='r')
    m = np.asarray(Image.open(mask_path).convert('L'), np.float32) / 255
    h, v = SHAPE[0] // BLOCK, SHAPE[1] // BLOCK
    crop = lambda a: a[:h * BLOCK, :v * BLOCK].reshape(h, BLOCK, v, BLOCK).swapaxes(1, 2).reshape(h, v, -1)
    wb, xb, mb = crop(w), crop(x), crop(m).mean(-1)
    wb = wb - wb.mean(-1, keepdims=True)
    xb = xb - xb.mean(-1, keepdims=True)
    rho = (wb * xb).sum(-1) / np.sqrt((wb ** 2).sum(-1) * (xb ** 2).sum(-1) + 1e-12)
    return rho.ravel(), mb.ravel()


def localize(pool: ProcessPoolExecutor, pattern_file):
    """Does the pattern drop out where FLUX changed the photo? Per image, the AUC of 'inside the edit' from the block
    correlation (low correlation = inside). The resaved originals with the same masks are the control (≈ 0.5)."""
    masks = WORK / 'flux' / 'masks'
    if not masks.exists():
        return
    rows = []
    for kind in ('edit-local', 'resave'):
        files = sorted((WORK / 'flux' / kind).glob('*.jpg'))
        jobs = [(f, masks / f'{f.stem}.png', pattern_file) for f in files]
        for f, r in zip(files, pool.map(_block_map, jobs)):
            if r is None:
                continue
            rho, inside = r
            a, b = rho[inside > 0.5], rho[inside < 0.05]
            if len(a) < 5 or len(b) < 5:
                continue
            rows.append(dict(set=kind, image=f.stem, area=float((inside > 0.5).mean()),
                             auc=auc(-a, -b), rho_inside=float(np.median(a)), rho_outside=float(np.median(b))))
    d = pd.DataFrame(rows)
    table = d.groupby('set').agg(images=('auc', 'size'), median_area=('area', 'median'), median_auc=('auc', 'median'),
                                 rho_inside=('rho_inside', 'median'), rho_outside=('rho_outside', 'median')).round(4)
    table.to_csv(RESULTS / 'localization.csv')
    print(table.to_string())


def main():
    s = strict_originals()
    patterns = {None: WORK / 'pattern_pool.npy', 'fam17': WORK / 'pattern_pool_17family.npy'}
    np.save(patterns[None], pooled())
    np.save(patterns['fam17'], pooled(models=FAM17))
    for m in NEW:
        patterns[m] = WORK / f'pattern_pool_without_{m.replace(" ", "_")}.npy'
        np.save(patterns[m], pooled(m))
    with ProcessPoolExecutor(8) as pool:
        forged = forge(s, pool, patterns['fam17'])
        localize(pool, patterns[None])
    if forged:
        pd.Series(forged).round(6).to_csv(RESULTS / 'forgery_strength.csv', header=False)
    reals = real_sets(s)
    rows = reals + flux_sets()
    # the baseline for forged fakes: real 16-family photos against the same 17-family pattern
    rows += [('real-16family vs 17-pattern', m, p) for k, m, p in reals if k == 'real-16+' and m in FAM16]
    pick = lambda kind, m: (patterns['fam17'] if kind in ('flux-forged', 'real-16family vs 17-pattern')
                            else patterns[m] if kind == 'real-16+' else patterns[None])
    jobs = [(p, pick(kind, m)) for kind, m, p in rows]
    with ProcessPoolExecutor(8) as pool:
        scores = list(pool.map(_score, jobs, chunksize=2))
    out = pd.DataFrame([dict(set=k, model=m, path=str(p), pce=v) for (k, m, p), v in zip(rows, scores)
                        if v is not None])
    out.to_csv(WORK / 'authenticity_scores.csv', index=False)        # private: has file names
    real = out.pce[out.set == 'real-16+'].to_numpy()
    base17 = out.pce[out.set == 'real-16family vs 17-pattern'].to_numpy()
    table = []
    for name, g in out.groupby('set', sort=False):
        x = g.pce.to_numpy()
        table.append(dict(set=name, images=len(x), median=np.median(x), q05=np.quantile(x, 0.05),
                          q95=np.quantile(x, 0.95), **{f'above{t}': (x > t).mean() for t in THRESHOLDS},
                          auc_vs_real16=np.nan if name.startswith('real-16') else
                          auc(base17 if name == 'flux-forged' else real, x)))
    table = pd.DataFrame(table).round(3)
    table.to_csv(RESULTS / 'authenticity.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
