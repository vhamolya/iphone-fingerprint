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
| Table 1, public reproduction | `experiments/03_real_iphones.py` | printed by the script |
| Table 2, strangers by model and iOS | `analysis/strangers_by_ios.py` | `analysis/results/strangers_by_ios.csv` |
| Pattern across models and frequencies | `analysis/pattern_structure.py` | `analysis/results/pattern_*.csv` |
| Table 3, line-ups and mitigations | `analysis/lineups.py`, `analysis/evaluate.py` | `analysis/results/lineups.csv` |
| Table 4, provenance check | `analysis/flux_make.py`, `analysis/authenticity.py` | `analysis/results/authenticity.csv`, `localization.csv`, `forgery_strength.csv` |

All but Table 1 need the private photo collection (`$CAMERA_LOOK`). Its photos, the lists of chosen photos and every
per-phone fingerprint stay outside the repository; only aggregate numbers are committed.
