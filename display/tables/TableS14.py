"""Supplementary Table 14: within-person slopes on the common sample and refit on the
participants with two or more recordings. Reads results/within_person/slopes.csv and
slopes_2plus.csv."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from display.labels import FACET_ORDER, flabel
from display.tables._format import num, write


def _cell(r):
    return (f"{num(r['within_slope'], pre=4, half_up=True)} "
            f"({num(r['ci_lo'], pre=4, half_up=True)} to "
            f"{num(r['ci_hi'], pre=4, half_up=True)})")


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "within_person"
    a = pd.read_csv(res / "slopes.csv").set_index("measure")
    b = pd.read_csv(res / "slopes_2plus.csv").set_index("measure")
    rows = [["Measure", f"Slope, all {int(a['n_subj'].max()):,} participants (95% CI)",
             f"Slope, {int(b['n_subj'].max())} with two or more recordings (95% CI)",
             "Difference"]]
    for k in [*FACET_ORDER, "PA", "MI"]:
        d = b.loc[k, "within_slope"] - a.loc[k, "within_slope"]
        rows.append([flabel(k, " "), _cell(a.loc[k]), _cell(b.loc[k]),
                     num(d, plus=True, pre=4)])
    write(rows, paths.tables / "TableS14.csv")


if __name__ == "__main__":
    main()
