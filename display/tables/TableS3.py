"""Supplementary Table 3: participants with a negative individual slope (OLS per person,
2+ and 3+ recordings) and with a negative mixed-model person-specific slope. Reads
results/pct_declining/pct_declining.csv."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from display.labels import FACET_ORDER, flabel
from display.tables._format import write

COUNTS = [("pct_ge5_facets_neg", "Negative on all five facets"),
          ("pct_ge4_facets_neg", "Negative on at least four facets"),
          ("pct_ge3_facets_neg", "Negative on at least three facets"),
          ("pct_0_facets_neg", "Negative on no facet")]


def main(paths=None):
    paths = paths or load_paths()
    t = pd.read_csv(paths.results / "pct_declining" / "pct_declining.csv").set_index("sample")
    a, b = t.loc["2+ recordings"], t.loc["3+ recordings"]
    rows = [["Measure", f"Individual slope, 2+ recordings (n = {int(a['n'])})",
             f"Individual slope, 3+ recordings (n = {int(b['n'])})",
             f"Mixed-model slope, 2+ recordings (n = {int(a['n'])})"]]
    for k in [*FACET_ORDER, "MI", "PA"]:
        rows.append([flabel(k, " "), f"{a[f'pct_neg_{k}']:.1f}", f"{b[f'pct_neg_{k}']:.1f}",
                     f"{a[f'pct_neg_blup_{k}']:.1f}"])
    for col, lab in COUNTS:
        rows.append([lab, f"{a[col]:.1f}", f"{b[col]:.1f}", "\u2013"])
    write(rows, paths.tables / "TableS3.csv")


if __name__ == "__main__":
    main()
