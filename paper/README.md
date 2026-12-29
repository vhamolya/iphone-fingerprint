# Paper: When Camera Fingerprints Collide

The arXiv preprint, in ACM `sigconf` format (the IH&MMSec template), with the scripts and results behind every
number in it.

```
paper/
  main.tex, references.bib   the paper
  figures/                   Figure 1, drawn by analysis/figures.py
  analysis/                  one script per experiment
  analysis/results/          aggregate numbers only (CSV); committed
```

## Build the paper

```bash
cd paper
make            # main.pdf (needs TeX Live with acmart and latexmk)
make arxiv      # arxiv.tar.gz: sources, figure and .bbl
```

- Red `[TODO: ...]` marks hold facts only the authors know. Set `\showtodosfalse` in `main.tex` to hide them.
- For the double-blind IH&MMSec version, change the first line to `\documentclass[sigconf,review,anonymous]{acmart}`.
  `\anon{...}` hides the code link.
- `references.bib`: every entry was checked against Crossref, DataCite, arXiv or the publisher. A few fields that
  could not be opened are marked "unchecked".

## Three levels of reproduction

| Level | What you need | What you get |
|---|---|---|
| 1. Check the numbers | this repo and [uv ↗](https://docs.astral.sh/uv/getting-started/installation/) | every number, table row and figure of the paper, from `analysis/results/` |
| 2. Public data | 199 MB of Commons photos; the photos of Loison et al.; the iRAW data set | Table 7, Table 3 (ProRAW), Table 9 (ΔsPCE under its original protocol) |
| 3. Everything | a collection of iPhone originals with a manifest (ours is private) | all other tables and Figure 1 |

### Level 1: check the numbers (no photos)

```bash
cd paper
make summary    # prints every number the paper quotes, block by block, and the LaTeX rows of Table 8
make figures    # redraws figures/strangers.pdf
```

`analysis/summary.py` reads only `analysis/results/*.csv`. Each block names the table or section it belongs to.

### Level 2: public data

Run these from the repository root.

**Table 7, public reproduction on Wikimedia Commons** (199 MB, a few minutes):

```bash
uv run experiments/fetch_photos.py
uv run experiments/03_real_iphones.py
```

**Table 9, ΔsPCE under its original protocol (photos of Loison et al.)** Their photo list and downloader are in
[github.com/Benjamin-Loison/PRNU_New_Hope ↗](https://github.com/Benjamin-Loison/PRNU_New_Hope) (`dataset/flickr.json`,
`dataset/download.py`). Download the iPhone 17 Pro Max photos so that they sit in
`$LOISON/Apple iPhone 17 Pro Max/<iOS version>/<user>/<photo id>.jpg` (default `$LOISON` is `~/Data/loison`). Flickr
users can withdraw originals: in December 2026, nine of the ten accounts still offered theirs.

```bash
uv run --group paper paper/analysis/loison.py         # results/loison.csv
```

`--metrics-only` recomputes the table from the scores of an earlier run, without reading the photos.

**Table 3, Apple ProRAW.** Download iRAW from IEEE DataPort
([doi 10.21227/pdr2-r313 ↗](https://doi.org/10.21227/pdr2-r313)) and put the main-camera folders at
`$CAMERA_LOOK/iraw/Device <letter> - <model>/Main/{Clear,Detailed}/*.DNG`. The data set states no licence; use it for
analysis only.

```bash
uv run --group paper paper/analysis/iraw.py           # results/iraw_halves.csv, iraw_scenes.csv
```

### Level 3: the collection

The other experiments need many phones per model. Ours come from a private collection of public photos (research
use only; it cannot be redistributed). To run them on your own collection, set `CAMERA_LOOK` to a folder with:

- `manifest.csv`, one row per photo, with at least the columns
  `id, file_path, file_kind, file_bytes, file_width, file_height, strict, phone, owner, date_taken, ios_major, dataset`.
  `file_path` is relative to the folder. `phone` is the model name ("iPhone 16 Pro"). `owner` identifies the
  photographer. `strict` is 1 for an unedited main-camera original at a native size, and `file_kind` is `original`.
- the photos at those paths.

`CAMERA_LOOK` defaults to `~/Data/camera-look/iphone`. Intermediate files (fingerprints, per-photo scores, lists of
chosen photos) go to `$CAMERA_LOOK/../work`, outside the repository. Only aggregate numbers are written to
`analysis/results/`.

Our copy of the collection sits on a server, and the scripts download the photos they choose over `rsync` from the
ssh host `camera-look`. Three flags control that, on every script that reads photos:

| Flag | Effect |
|---|---|
| `--dry-run` | print how many photos and gigabytes the script would use, and stop |
| `--fetch-only` | download the photos and stop |
| `--offline` | never download; use the photos on disk and skip the rest |

Run in this order, from the repository root. The time is for a 16-core Apple-silicon laptop.

```bash
R="uv run --group paper paper/analysis"

# Section 4: what the collection holds
$R/collection.py                                  # results/collection.csv

# Figure 1 and Table 2: the strangers test (about 17 GB of photos each)
$R/strangers_all.py                               # results/strangers_all.csv
$R/strangers_all.py --portrait                    # results/portrait_share.csv
$R/strangers_by_ios.py                            # results/strangers_by_ios.csv

# Table 8: line-ups on 31 models (about 10 min and 2 to 3 GB per model), then the metrics of all scores
$R/lineups.py "iPhone 6s" "iPhone 7" "iPhone 8" "iPhone X" "iPhone XR" "iPhone XS" "iPhone 11" "iPhone 11 Pro" \
    "iPhone SE (2nd generation)" "iPhone 12" "iPhone 12 Pro" "iPhone 13" "iPhone 13 Pro" "iPhone 14" \
    "iPhone 14 Pro" "iPhone 15" "iPhone 15 Plus" "iPhone 15 Pro" "iPhone 15 Pro Max" "iPhone 16" "iPhone 16 Plus" \
    "iPhone 16 Pro" "iPhone 16 Pro Max" "iPhone 16e" "iPhone 17" "iPhone 17 Pro" "iPhone 17 Pro Max" "iPhone Air" \
    "iPhone 17e" "iPhone 18 Pro" "iPhone 18 Pro Max"
$R/evaluate.py                                    # results/lineups.csv

# Table 5: the shared pattern from a pool of about 2,700 photos of ten models (about 11 GB more)
$R/big_pool.py                                    # results/big_pool.csv

# Sections 5.1 and 5.3: the strangers test and four line-ups with two other noise filters (no new photos)
$R/denoisers.py                                   # results/denoisers_strangers.csv, denoisers_lineups.csv

# Table 6: copies (nine variants of the line-ups of eight models)
$R/resave.py "iPhone 11" "iPhone 13" "iPhone 14 Pro" "iPhone 15" "iPhone 16" "iPhone 16 Pro" "iPhone 17" "iPhone 17 Pro"   # results/resave.csv

# Section 5.1: the same pattern on every iOS version (also needs the photos of Loison et al.)
$R/cross_ios.py                                   # results/cross_ios.csv

# Appendix D: the provenance signal
$R/authenticity.py                                # genuine photos first: the edits start from their scores
#   ... generate the images with flux_make.py, see below ...
$R/authenticity.py                                # results/authenticity.csv, localization.csv, forgery_strength.csv

# Section 5.1: one pattern across models, and its spectrum (after lineups.py and authenticity.py)
$R/pattern_structure.py                           # results/pattern_across_models.csv, pattern_by_frequency.csv
```

**Generated and edited images.** `flux_make.py` runs FLUX 3 Image Klein in its own environment (PyTorch and a pinned
commit of Diffusers; the command is in the script's first lines). It expects the model weights in
`~/Data/models/flux-3-image-klein` (about 37 GB, under the model's non-commercial licence) and has four stages, run in
this order: `t2i`, `edit-captions`, `edit`, `composite`. The images
stay under `$CAMERA_LOOK/../work/flux/`.

All scripts use fixed seeds, so a rerun on the same photos gives the same numbers. A rerun on another collection, or
after photos have left the server, gives different phones and therefore somewhat different numbers.

## Which script makes which result

| In the paper | Script | Results file |
|---|---|---|
| Section 4, the collection | `analysis/collection.py`, `analysis/strangers_all.py --portrait` | `collection.csv`, `portrait_share.csv` |
| Table 7, public reproduction | `experiments/03_real_iphones.py` | printed by the script |
| Figure 1, strangers test on 44 models | `analysis/strangers_all.py`, `analysis/figures.py` | `strangers_all.csv` |
| Table 2, strangers test by iOS version | `analysis/strangers_by_ios.py` | `strangers_by_ios.csv` |
| Section 5.1, pattern across models and frequencies | `analysis/pattern_structure.py` | `pattern_across_models.csv`, `pattern_by_frequency.csv` |
| Section 5.1, pattern across iOS versions | `analysis/cross_ios.py` | `cross_ios.csv` |
| Sections 5.1 and 5.3, other noise filters | `analysis/denoisers.py` | `denoisers_strangers.csv`, `denoisers_lineups.csv` |
| Table 5, projection with a large pool | `analysis/big_pool.py` | `big_pool.csv` |
| Table 3, Apple ProRAW | `analysis/iraw.py` | `iraw_halves.csv`, `iraw_scenes.csv` |
| Tables 4 and 8, line-ups and corrections | `analysis/lineups.py`, `analysis/evaluate.py` | `lineups.csv` |
| Figure 2, bootstrap intervals of the line-ups | `analysis/intervals.py` (after `lineups.py`; saved scores only), then `analysis/figures.py` | `intervals.csv`, `intervals_groups.csv` |
| Section 5.6, strangers test on resized photos | `analysis/resize_pattern.py` | `resize_pattern.csv` |
| Section 5.3, accounts with two phones (simulation) | `analysis/label_noise.py` (after `lineups.py`) | `label_noise.csv` |
| Section 5.6, copies of the test photo only | `analysis/copies_one_sided.py` (after `lineups.py`) | `copies_one_sided.csv` |
| Section 5.3, accounts against known devices | `analysis/groundtruth.py` (after `lineups.py`) | `groundtruth.csv` |
| Section 5.1, the pattern in HEIC files | `analysis/heic_check.py` (run with `--with pillow-heif`) | `heic_check.csv` |
| Section 5.4, ablation of the normalisation | `analysis/norm_ablation.py` (after `lineups.py`; reads saved scores only) | `norm_ablation.csv` |
| Table 9, ΔsPCE under its original protocol (photos of Loison et al.) | `analysis/loison.py` | `loison.csv` |
| Section 5.5, independent test on their phones | `analysis/loison_pool.py` (after `big_pool.py`) | `loison_pool.csv` |
| Section 5.1, learned denoiser | `analysis/denoiser_drunet.py` (own environment with PyTorch; see its docstring) | `denoiser_drunet.csv` |
| Appendix D, provenance check with the large pool | `analysis/authenticity_pool.py` (after `big_pool.py` and `authenticity.py`) | `authenticity_pool.csv`, `localization_pool.csv` |
| Table 6, copies | `analysis/resave.py` | `resave.csv` |
| Appendix D, provenance signal | `analysis/flux_make.py`, `analysis/authenticity.py` | `authenticity.csv`, `localization.csv`, `forgery_strength.csv` |
| Every number in the text | `analysis/summary.py` | reads all of the above |

`analysis/common.py` holds what the scripts share: the manifest filter, the downloader and the fingerprint of a list
of photos. The method itself is [`fingerprint.py`](../fingerprint.py) at the repository root.

## Data rules

- The collection, the photos of Loison et al. and iRAW are used for analysis only.
- No photo, crop, fingerprint, list of photos or list of photographers goes into the repository. The results files
  hold aggregate numbers.
- The generated and edited images are not released.
