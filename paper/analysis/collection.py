"""What the collection holds: the counts quoted in the paper's data section.

Run: uv run --group paper paper/analysis/collection.py
Writes paper/analysis/results/collection.csv (numbers only).
"""
import pandas as pd

from common import DATA, RESULTS, strict_originals


def main():
    m = pd.read_csv(DATA / 'manifest.csv', low_memory=False)
    s = m[(m.strict == 1) & (m.file_kind == 'original')]
    used = strict_originals()
    rows = [dict(what='strict originals', value=len(s)),
            dict(what='models among them', value=s.phone.nunique()),
            dict(what='full 4:3 frames at 12 or 24 megapixels', value=len(used)),
            dict(what='models among those', value=used.phone.nunique()),
            dict(what='photographers among those', value=used.owner.nunique()),
            dict(what='most photos of one photographer and model', value=int(s.groupby(['phone', 'owner']).size().max()))]
    rows += [dict(what=f'strict originals from {name}', value=n) for name, n in s.dataset.value_counts().items()]
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / 'collection.csv', index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
