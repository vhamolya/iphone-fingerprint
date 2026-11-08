# Paper: When Camera Fingerprints Collide

The arXiv preprint of the post, in ACM `sigconf` format (the IH&MMSec template).

```bash
cd paper
make            # main.pdf (needs TeX Live with acmart)
make figures    # rebuild figures/*.pdf from results.py
make arxiv      # arxiv.tar.gz: sources, .bbl and figures
```

- `main.tex`: the paper. Red `[TODO: ...]` marks hold facts only the authors know. Set `\showtodosfalse` to hide them.
- For the double-blind IH&MMSec version, change the first line to `\documentclass[sigconf,review,anonymous]{acmart}`.
  `\anon{...}` hides the code link, the post and the household phones.
- `results.py`: every number in the figures, copied from the post's tables.
- `references.bib`: entries marked "unchecked" need a final check.
