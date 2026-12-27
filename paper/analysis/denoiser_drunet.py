"""The strangers test with a learned denoiser: DRUNet (Zhang et al., 2022) in place of the wavelet filter.

For each of the 44 models, the groups of strangers of strangers_all.py are filtered twice, by the paper's wavelet
filter and by DRUNet (grey model, noise level σ = 5), on the central 2048 × 2048 pixels of each photo, which keeps
the run to a few hours on a laptop GPU. Both filters see the same pixels, so the wavelet column is the reference for the
smaller frame. The fingerprint, the clean-up and the PCE are unchanged.

The network definition and the weights are downloaded from github.com/cszn/KAIR (MIT licence) into
WORK/models/kair on the first run. It needs PyTorch, so it runs in its own environment:

  uv run --no-project --python 3.12 --with torch --with numpy --with pillow --with scipy --with PyWavelets \\
      --with pandas paper/analysis/denoiser_drunet.py

Writes paper/analysis/results/denoiser_drunet.csv (numbers only).
"""
import hashlib
import sys
import urllib.request

import numpy as np
import pandas as pd

sys.argv.append('--offline')           # only photos that the earlier runs downloaded

from common import DATA, RESULTS, WORK, fp, strict_originals  # noqa: E402
from strangers_all import plan  # noqa: E402

CROP = 2048
TILE, MARGIN = 1024, 32
SHA256 = {                             # of the files this script was run with; anything else is refused
    'models/network_unet.py': '8043b6350f1589d5f08892e3be0b4d12c5a502058014285107b7360696d12bf5',
    'models/basicblock.py': '48406db8867394ac5ae233ebeec7711ac10acfc3a6bbf0072c33aa77d659b6fd',
    'drunet_gray.pth': 'e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4',
}
KAIR = WORK / 'models' / 'kair'
SOURCES = {
    'models/network_unet.py': 'https://raw.githubusercontent.com/cszn/KAIR/master/models/network_unet.py',
    'models/basicblock.py': 'https://raw.githubusercontent.com/cszn/KAIR/master/models/basicblock.py',
    'drunet_gray.pth': 'https://github.com/cszn/KAIR/releases/download/v1.0/drunet_gray.pth',
}


def drunet():
    import torch
    for name, url in SOURCES.items():
        if not (KAIR / name).exists():
            (KAIR / name).parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, KAIR / name)
        # checked before anything is imported or unpickled: the code and the weights must be the files we read
        assert hashlib.sha256((KAIR / name).read_bytes()).hexdigest() == SHA256[name], f'{name} is not the inspected file'
    sys.path.insert(0, str(KAIR))
    from models.network_unet import UNetRes
    net = UNetRes(in_nc=2, out_nc=1, nc=[64, 128, 256, 512], nb=4, act_mode='R', downsample_mode='strideconv',
                  upsample_mode='convtranspose', bias=False)
    # The weights are a pickle in PyTorch's old format, which the safe loader cannot read. This exact file was
    # inspected without running it: it builds an OrderedDict of float tensors and imports nothing else.
    weights = KAIR / 'drunet_gray.pth'
    net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=False))
    device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    net = net.eval().to(device)

    def residual(photo: np.ndarray, sigma: float = fp.SIGMA) -> np.ndarray:
        """W = I − F(I) with F = DRUNet, in tiles with a margin of real pixels; less the row and column means."""
        padded = np.pad(photo, MARGIN, mode='reflect')
        out = np.empty_like(photo)
        for y in range(0, photo.shape[0], TILE):
            for x in range(0, photo.shape[1], TILE):
                tile = padded[y:y + TILE + 2 * MARGIN, x:x + TILE + 2 * MARGIN]
                t = torch.from_numpy(tile / 255)[None, None].to(device)
                with torch.no_grad():
                    clean = net(torch.cat([t, torch.full_like(t, sigma / 255)], 1))[0, 0].cpu().numpy() * 255
                h, w = min(TILE, photo.shape[0] - y), min(TILE, photo.shape[1] - x)
                out[y:y + h, x:x + w] = (tile - clean)[MARGIN:MARGIN + h, MARGIN:MARGIN + w]
        return (out - out.mean(1, keepdims=True) - out.mean(0, keepdims=True)).astype(np.float32)
    return residual


def main():
    filters = dict(wavelet=fp.noise, drunet=drunet())
    cells = plan(strict_originals())
    done = RESULTS / 'denoiser_drunet.csv'                 # an interrupted run continues after its finished models
    rows = pd.read_csv(done).to_dict('records') if done.exists() else []
    for model in dict.fromkeys(c['model'] for c in cells):
        mine = [c for c in cells if c['model'] == model]
        if not mine or any(r['model'] == model for r in rows):
            continue
        top, bottom = {}, {}
        for p in sorted({p for c in mine for p in c['a'] + c['b']}):
            try:
                photo = fp.load(DATA / p)
            except Exception:
                continue
            if min(photo.shape) < CROP + 2 * MARGIN:
                continue
            y, x = (photo.shape[0] - CROP) // 2, (photo.shape[1] - CROP) // 2
            photo = np.ascontiguousarray(photo[y:y + CROP, x:x + CROP])
            top[p] = {f: noise(photo) * photo for f, noise in filters.items()}
            bottom[p] = photo * photo
        for c in mine:
            row = dict(model=model, split=c['split'])
            for f in filters:
                ks = []
                for half in 'ab':
                    used = [p for p in c[half] if p in top]
                    k = sum(top[p][f].astype(np.float64) for p in used) / (sum(bottom[p].astype(np.float64) for p in used) + 1)
                    ks.append(fp.clean_up(k.astype(np.float32)))
                    row[f'photos_{half}'] = len(used)
                row[f] = round(fp.pce(*ks), 1)
            rows.append(row)
            print(row, flush=True)
        pd.DataFrame(rows).to_csv(done, index=False)
    print(pd.DataFrame(rows).groupby('model', sort=False)[list(filters)].median().round(1).to_string())


if __name__ == '__main__':
    main()
