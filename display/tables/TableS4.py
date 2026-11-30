"""Supplementary Table 4: facet slopes mutually adjusted for the other four facets, and
each facet's DLGI weight. Reads results/within_person/mutual_adjustment.csv."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from dlgait.facets import DLGI_WEIGHTS
from display.labels import FACET_ORDER, flabel
from display.tables._format import num, pval, write

HEADER = ["Facet", "Attenuation under mutual adjustment (%)",
          "Adjusted slope (SD per year)", "95% CI", "P",
          "Weight in the DLGI (PC1 loading)"]


def main(paths=None):
    paths = paths or load_paths()
    t = pd.read_csv(paths.results / "within_person" / "mutual_adjustment.csv")
    t = t.set_index("level")
    rows = [HEADER]
    for k in FACET_ORDER:
        r = t.loc[k]
        rows.append([flabel(k, " "), num(r["attenuation_pct"], 1),
                     num(r["adj_all_slope"], plus=True, pre=4),
                     f"{num(r['adj_all_ci_lo'], plus=True, pre=4)} to "
                     f"{num(r['adj_all_ci_hi'], plus=True, pre=4)}",
                     pval(r["adj_all_p"]), num(DLGI_WEIGHTS[k], 2)])
    write(rows, paths.tables / "TableS4.csv")


if __name__ == "__main__":
    main()
