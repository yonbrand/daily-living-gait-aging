"""Share of participants whose individual slope is negative (Supplementary Table 3).

Per-person OLS slopes as in Supplementary Fig. 1 (score -> baseline z -> residual on
sex, education, wear days and device -> straight line against age, for participants
with 2+ recordings spanning >= 0.5 y), on the common sample of the longitudinal
analyses (recordings scorable on the five facets, the DLGI and physical activity). A
negative slope is counted as observed decline, not as established individual decline.
The mixed-model column uses the person-specific slopes (fixed + random age slope) of
the Fig. 2 random-slope models.

Writes results/pct_declining/pct_declining.csv.

    python -m analyses.pct_declining
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dlgait import within_person as W  # noqa: E402
from dlgait.columns import ID_COL  # noqa: E402
from dlgait.config import load_paths  # noqa: E402
from dlgait.facets import FACETS, REPORTED  # noqa: E402
from dlgait.stats.lmm import blup_slopes  # noqa: E402


def compute(paths):
    full = W.score_map(W.load_map(paths))
    df = W.common_sample(full)
    slopes = pd.DataFrame(W.per_person_slopes(df, keys=REPORTED))
    blups = {}
    for k in REPORTED:
        fixed, b = blup_slopes(df, f"pc_{k}")
        blups[k] = b
        print(f"[blup] {k}: fixed within slope {fixed:.3f}"
              + ("" if b is not None else " (random-intercept fallback, no BLUP)"))
    n_rec = df.groupby(ID_COL).size()
    rows = []
    for label, keep in (("2+ recordings", n_rec.index[n_rec >= 2]),
                        ("3+ recordings", n_rec.index[n_rec >= 3])):
        s = slopes.loc[slopes.index.intersection(keep)].dropna(subset=FACETS + ["MI"])
        n_neg = (s[FACETS] < 0).sum(axis=1)
        row = {"sample": label, "n": len(s)}
        for k in REPORTED:
            v = s[k].dropna()
            row[f"pct_neg_{k}"] = 100 * (v < 0).mean()
            row[f"median_slope_{k}"] = v.median()
            b = blups[k]
            row[f"pct_neg_blup_{k}"] = (100 * (b.reindex(s.index).dropna() < 0).mean()
                                        if b is not None else np.nan)
        for m in (5, 4, 3):
            row[f"pct_ge{m}_facets_neg"] = 100 * (n_neg >= m).mean()
        row["pct_0_facets_neg"] = 100 * (n_neg == 0).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "pct_declining"
    out.mkdir(parents=True, exist_ok=True)
    t = compute(paths)
    t.to_csv(out / "pct_declining.csv", index=False)
    print(t.round(1).T.to_string())


if __name__ == "__main__":
    main()
