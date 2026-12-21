# Paper: When Camera Fingerprints Collide

The arXiv preprint, in ACM `sigconf` format (the IH&MMSec template).

```bash
cd paper
make            # main.pdf (needs TeX Live with acmart)
make arxiv      # arxiv.tar.gz: sources and .bbl
```

- `main.tex`: the paper. Red `[TODO: ...]` marks hold facts only the authors know. Set `\showtodosfalse` to hide them.
- For the double-blind IH&MMSec version, change the first line to `\documentclass[sigconf,review,anonymous]{acmart}`.
  `\anon{...}` hides the code link.
- `references.bib`: entries marked "unchecked" need a final check.

Every number in the paper comes from a script that can be run again:

| In the paper | Script | Results |
|---|---|---|
| Public reproduction on Commons | `experiments/03_real_iphones.py` | printed by the script |
| Strangers test, 44 models | `analysis/strangers_all.py` | `analysis/results/strangers_all.csv` |
| Strangers test by model and iOS | `analysis/strangers_by_ios.py` | `analysis/results/strangers_by_ios.csv` |
| Pattern across models and frequencies | `analysis/pattern_structure.py` | `analysis/results/pattern_*.csv` |
| Pattern across iOS versions | `analysis/cross_ios.py` | `analysis/results/cross_ios.csv` |
| Apple ProRAW (iRAW) | `analysis/iraw.py` | `analysis/results/iraw_halves.csv`, `iraw_scenes.csv` |
| Line-ups and mitigations, 31 models | `analysis/lineups.py`, `analysis/evaluate.py` | `analysis/results/lineups.csv` |
| Copies: resizing and recompression | `analysis/resave.py` | `analysis/results/resave.csv` |
| Comparison with Loison et al. | `analysis/loison.py` | `analysis/results/loison.csv` |
| Provenance check | `analysis/flux_make.py`, `analysis/authenticity.py` | `analysis/results/authenticity.csv`, `localization.csv`, `forgery_strength.csv` |

All but the first need the private photo collection (`$CAMERA_LOOK`). `iraw.py` reads the public iRAW set from
`$CAMERA_LOOK/iraw`, and `loison.py` and `cross_ios.py` read the photos listed by Loison et al. from `$LOISON`. The
photos, the lists of chosen photos and every
per-phone fingerprint stay outside the repository; only aggregate numbers are committed.
