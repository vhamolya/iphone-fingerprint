"""Generated images for authenticity.py, made with FLUX 3 Image Klein on Apple silicon.

  t2i   text-to-image at GEN (4:3), upscaled to the 24 MP frame with Lanczos and saved as JPEG, quality 92, the way a
        forger would pass an image off as an iPhone 16 original.

Captions are full scene descriptions written here, so the 18 GB prompt upsampler is not needed for text-to-image.
The images stay under WORK/flux/<set>/, outside the repo.

Run (a separate environment, not the analysis one):
  uv run --no-project --python 3.12 --with torch --with torchvision \
      --with "diffusers @ git+https://github.com/huggingface/diffusers.git@2458000e824a9db14a4771ae5f451f226e3bd816" --with transformers --with accelerate \
      --with safetensors --with pillow python paper/analysis/flux_make.py t2i
"""
import itertools
import os
import re
import sys
import time
from pathlib import Path

DATA = Path(os.environ.get('CAMERA_LOOK', Path.home() / 'Data/camera-look/iphone'))
WORK = DATA.parent / 'work'
MODEL = Path.home() / 'Data/models/flux-3-image-klein'
GEN = (2048, 1536)            # width, height generated
FRAME = (5712, 4284)          # width, height stored by an iPhone 16 at 24 MP
QUALITY = 92

SCENES = [
    'a kitchen counter with a bowl of lemons, a wooden cutting board and a kettle',
    'a city street crossing with pedestrians, traffic lights and shop fronts',
    'a golden retriever lying on a living-room rug next to a sofa',
    'a plate of pasta with basil on a restaurant table, a glass of water behind it',
    'a mountain lake with pine trees on the shore and a rocky peak behind',
    'a child\'s bicycle leaning on a garden fence with flower beds',
    'a busy farmers market stall with crates of tomatoes, peppers and apples',
    'an office desk with a laptop, a mug of coffee and a notebook',
    'a sandy beach with gentle waves, a beach umbrella and footprints',
    'a cathedral facade seen from the square in front of it',
    'a bookshelf full of paperbacks in a small apartment',
    'a parked car on a suburban driveway beside a garage door',
    'a forest trail covered in fallen leaves between tall trees',
    'a cat sitting on a windowsill looking at the street below',
    'a birthday cake with lit candles on a dining table',
    'a train platform with a commuter train arriving',
    'a vegetable garden with raised beds and a watering can',
    'a snowy park with benches, bare trees and a lamp post',
    'a cafe interior with a barista behind the counter and pastries on display',
    'a harbour with small fishing boats moored at a wooden pier',
]
LIGHT = [
    'Bright midday daylight, crisp shadows, natural colors.',
    'Soft overcast light in the late afternoon, muted colors, gentle contrast.',
]


def captions():
    for i, (scene, light) in enumerate(itertools.product(SCENES, LIGHT)):
        yield i, (f'A candid, unedited photograph taken with the main camera of a smartphone: {scene}. {light} '
                  'Realistic detail and texture, natural perspective, no filters, slight sensor noise in the shadows.')


def load():
    import torch
    from diffusers import ModularPipeline
    blocks = ModularPipeline.from_pretrained(MODEL).blocks
    blocks.sub_blocks.pop('prompt_upsampler')
    pipe = blocks.init_pipeline(MODEL)
    pipe.load_components(dtype={'vae': torch.float32, 'default': torch.bfloat16})
    pipe.to('mps')
    pipe.vae.enable_tiling()
    return pipe


def save(img, path: Path, size=FRAME):
    from PIL import Image
    img = img.convert('RGB')
    if size and img.size != size:
        img = img.resize(size, Image.LANCZOS)
    img.save(path, quality=QUALITY, subsampling=2)


# ----- edits of real iPhone 16+ photos -----------------------------------------------------------------------------
# Objects only, and only photos with no people in them: FLUX re-renders the whole frame, so any person in a source
# photo would come out as a synthetic copy. The upsampler's caption describes everything in the frame; a photo whose
# caption mentions a person is skipped.
EDITS = [
    'Remove the most prominent inanimate object in the foreground and fill its area with a natural continuation of '
    'the background.',
    'Add a red umbrella leaning against something in the scene, matching the light and perspective.',
    'Add a small potted plant on the nearest flat surface, matching the light and perspective.',
    'Change the color of the largest object in the scene to bright blue, keeping its texture and shading.',
    'Replace the background behind the main subject with a different but plausible setting of the same kind.',
]
N_EDITS = 40
PUP = Path.home() / 'Data/models/flux-3-image-klein-pup'
# For each EXIF orientation, the transpose that undoes PIL's exif_transpose
UNDO = {2: 0, 3: 3, 4: 1, 5: 5, 6: 2, 7: 6, 8: 4}   # Image.Transpose values; e.g. 6 is undone with ROTATE_90 (2)


PEOPLE = re.compile(r'\b(man|men|woman|women|person|persons|people|child|children|kid|kids|boy|boys|girl|girls|baby|'
                    r'his|her|hers|him|he|she|face|faces|figure|figures|pedestrian|pedestrians|crowd|human|humans|'
                    r'adult|adults|someone|tourist|tourists|hand|hands|selfie|portrait)\b', re.I)


def sources():
    """Held-out iPhone 16+ test photos that carry the pattern clearly (PCE > 500), in random order, spread over the
    models; edit_captions takes them until N_EDITS have no people in them."""
    import pandas as pd
    d = pd.read_csv(WORK / 'authenticity_scores.csv')
    d = d[(d.set == 'real-16+') & (d.pce > 500)].sample(frac=1, random_state=2027)
    d['k'] = d.groupby('model').cumcount()
    return list(d.sort_values(['k', 'model']).path)


def upright(path):
    """The photo turned upright, and the EXIF orientation that was undone."""
    from PIL import Image, ImageOps
    im = Image.open(path)
    o = im.getexif().get(0x0112, 1)
    return ImageOps.exif_transpose(im).convert('RGB'), o


def to_stored(img, orientation):
    from PIL import Image
    return img if orientation in (1, None) else img.transpose(Image.Transpose(UNDO[orientation]))


def edit_captions():
    """Stage 1, the upsampler alone: one full caption per (photo, instruction), from the photo and the instruction."""
    import json
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from diffusers.modular_pipelines.flux3.prompt_upsampler import prepare_references, upsample_prompt
    out = WORK / 'flux' / 'edit_captions.json'          # private: names collection files
    done = json.loads(out.read_text()) if out.exists() else {}
    model = Qwen3_5ForConditionalGeneration.from_pretrained(PUP, dtype=torch.bfloat16).to('mps')
    processor = AutoProcessor.from_pretrained(PUP)
    i = sum(1 for v in done.values() if v['use'])
    for path in sources():
        if i == N_EDITS:
            break
        if path in done:
            continue
        img, _ = upright(path)
        t = time.time()
        cap = upsample_prompt(model, processor, EDITS[i % len(EDITS)], prepare_references(img))
        use = not PEOPLE.search(cap)
        done[path] = dict(i=i if use else None, use=use, instruction=EDITS[i % len(EDITS)], caption=cap)
        out.write_text(json.dumps(done, indent=1))
        print(f'caption {i:03d}  {time.time() - t:.0f} s  {"kept" if use else "skipped: people"}', flush=True)
        i += use


def edit():
    """Stage 2, FLUX without the upsampler: edit each photo at GEN size, then make
      edit-global  the whole edited image at the full frame
      edit-local   a first composite from the pixel difference; composite() replaces it with a known mask
      resave       the original saved again the same way (JPEG quality 92), the control for recompression"""
    import json
    import numpy as np
    import torch
    from PIL import Image, ImageFilter
    caps = json.loads((WORK / 'flux' / 'edit_captions.json').read_text())
    dirs = {k: WORK / 'flux' / k for k in ('edit-global', 'edit-local', 'resave', 'masks')}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    pipe = None
    for path, c in caps.items():
        if not c['use']:
            continue
        name = f'{c["i"]:03d}'
        if (dirs['edit-local'] / f'{name}.jpg').exists():
            continue
        pipe = pipe or load()
        src, o = upright(path)
        gen = GEN if src.width >= src.height else GEN[::-1]
        t = time.time()
        out = pipe(prompt=c['caption'], image=src.resize(gen, Image.LANCZOS),
                   generator=torch.Generator().manual_seed(c['i']), output='images')[0].convert('RGB')
        if out.size != gen:
            out = out.resize(gen, Image.LANCZOS)
        # the changed region: a large, smoothed difference from the original at the same size
        diff = np.abs(np.asarray(out, np.float32) - np.asarray(src.resize(gen, Image.LANCZOS), np.float32)).mean(2)
        diff = np.asarray(Image.fromarray(diff.astype(np.uint8)).filter(ImageFilter.GaussianBlur(4)))
        mask = Image.fromarray(((diff > 20) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(9))
        mask_full = mask.resize(src.size, Image.NEAREST).filter(ImageFilter.GaussianBlur(2))
        edited_full = out.resize(src.size, Image.LANCZOS)
        local = Image.composite(edited_full, src, mask_full)
        save(to_stored(edited_full, o), dirs['edit-global'] / f'{name}.jpg', None)     # already full size
        save(to_stored(local, o), dirs['edit-local'] / f'{name}.jpg', None)
        save(to_stored(src, o), dirs['resave'] / f'{name}.jpg', None)
        to_stored(mask_full, o).save(dirs['masks'] / f'{name}.png')
        area = (np.asarray(mask_full) > 127).mean()
        print(f'edit {name}  {time.time() - t:.0f} s  changed area {area:.1%}', flush=True)


def t2i():
    import torch
    out = WORK / 'flux' / 't2i'
    out.mkdir(parents=True, exist_ok=True)
    pipe = None
    for i, cap in captions():
        path = out / f'{i:03d}.jpg'
        if path.exists():
            continue
        pipe = pipe or load()
        t = time.time()
        img = pipe(prompt=cap, width=GEN[0], height=GEN[1], generator=torch.Generator().manual_seed(i),
                   output='images')[0]
        save(img, path)
        print(f'{path.name}  {time.time() - t:.0f} s', flush=True)


def composite():
    """Stage 3, no model: rebuild edit-local with known masks. FLUX re-lays the whole frame during an edit (objects
    shift and scale), so the difference from the original is high almost everywhere and says nothing about where the
    edit is. Instead, the edited pixels go into one random ellipse covering 5-25% of the frame, and the original
    (not recompressed) everywhere else: the composite a forger with an inpainting tool makes, with an exact mask."""
    import json
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter
    caps = json.loads((WORK / 'flux' / 'edit_captions.json').read_text())
    for path, c in caps.items():
        if not c['use']:
            continue
        name = f'{c["i"]:03d}'
        edited = WORK / 'flux' / 'edit-global' / f'{name}.jpg'
        if not edited.exists():
            continue
        src = Image.open(path).convert('RGB')                # stored order, like the edit-global file
        out = Image.open(edited).convert('RGB')
        rng = np.random.default_rng([2027, c['i']])
        w, h = src.size
        area = rng.uniform(0.05, 0.25) * w * h
        aspect = rng.uniform(0.6, 1.6)
        a = np.sqrt(area / np.pi * aspect)                   # semi-axes, a·b·π = area
        b = area / (np.pi * a)
        cx, cy = rng.uniform(a, w - a), rng.uniform(b, h - b)
        mask = Image.new('L', src.size, 0)
        ImageDraw.Draw(mask).ellipse((cx - a, cy - b, cx + a, cy + b), fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(3))
        save(Image.composite(out, src, mask), WORK / 'flux' / 'edit-local' / f'{name}.jpg', None)
        mask.save(WORK / 'flux' / 'masks' / f'{name}.png')
        print(f'composite {name}  ellipse {(np.asarray(mask) > 127).mean():.1%} of the frame', flush=True)


if __name__ == '__main__':
    {'t2i': t2i, 'edit-captions': edit_captions, 'edit': edit, 'composite': composite}[sys.argv[1]]()
