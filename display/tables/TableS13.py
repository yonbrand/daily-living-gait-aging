"""Supplementary Table 13: facet scores built with equal weights or from the second
principal component, against the primary PC1 score. The PC1 slope is Extended Data
Table 1's (results/within_person/slopes.csv) and the PC1 hazard ratio Table 2's
(results/map_mortality/mortality_forest.csv); the alternatives are from
results/pc1_sensitivity/pc1_sensitivity.csv."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from display.labels import FACET_ORDER, flabel
from display.tables._format import num, write

DASH = "–"


def slope(v, lo, hi, stored=False):
    """stored=True: Extended Data Table 1's value, stored at 4 dp and rounded half up;
    otherwise rounded from full precision."""
    if stored:
        return (f"{num(v, pre=4, half_up=True)} ({num(lo, pre=4, half_up=True)} to "
                f"{num(hi, pre=4, half_up=True)})")
    return f"{num(v)} ({num(lo)} to {num(hi)})"


def hr(v, lo, hi):
    return "%.2f (%.2f–%.2f)" % (v, lo, hi)


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results
    t = pd.read_csv(res / "pc1_sensitivity" / "pc1_sensitivity.csv").set_index(
        ["facet", "score"])
    sl = pd.read_csv(res / "within_person" / "slopes.csv").set_index("measure")
    mort = pd.read_csv(res / "map_mortality" / "mortality_forest.csv").set_index("key")
    rows = [["Measure", "r, equal weights vs PC1", "Slope, PC1", "Slope, equal weights",
             "Slope, PC2", "Mortality HR, PC1", "Mortality HR, equal weights",
             "Mortality HR, PC2"]]
    for k in [*FACET_ORDER, "MI"]:
        eq = t.loc[(k, "EQ")]
        p1, m1 = sl.loc[k], mort.loc[k]
        pc2 = t.loc[(k, "PC2")] if (k, "PC2") in t.index else None
        rows.append([
            flabel(k, " "), f"{eq['r_with_PC1_baseline']:.2f}",
            slope(p1["within_slope"], p1["ci_lo"], p1["ci_hi"], stored=True),
            slope(eq["slope"], eq["slope_lo"], eq["slope_hi"]),
            DASH if pc2 is None else slope(pc2["slope"], pc2["slope_lo"], pc2["slope_hi"]),
            hr(m1["HR"], m1["ci_lo"], m1["ci_hi"]),
            hr(eq["HR"], eq["HR_lo"], eq["HR_hi"]),
            DASH if pc2 is None else hr(pc2["HR"], pc2["HR_lo"], pc2["HR_hi"])])
    write(rows, paths.tables / "TableS13.csv")


if __name__ == "__main__":
    main()
