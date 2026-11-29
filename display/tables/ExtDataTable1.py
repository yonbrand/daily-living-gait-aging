"""Extended Data Table 1: within-person slopes of the seven measures on the common sample,
with the quadratic change-in-rate term. Reads results/within_person/slopes.csv and
change_in_rate.csv."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from display.labels import FACET_ORDER, flabel
from display.tables._format import num, pval, write

ORDER = [*FACET_ORDER, "PA", "MI"]

HEADER = ["Facet or measure", "Within-person slope (baseline SD per year)", "95% CI",
          "P", "N participants", "N recordings in model", "N with 2+ recordings",
          "Change in rate (SD per year squared)", "P for change in rate"]


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "within_person"
    s = pd.read_csv(res / "slopes.csv").set_index("measure")
    c = pd.read_csv(res / "change_in_rate.csv").set_index("measure")
    rows = [HEADER]
    for k in ORDER:
        r, q = s.loc[k], c.loc[k]
        rows.append([
            flabel(k, " "), num(r["within_slope"], pre=4, half_up=True),
            f"{num(r['ci_lo'], pre=4, half_up=True)} to {num(r['ci_hi'], pre=4, half_up=True)}", pval(r["p"]),
            f"{int(r['n_subj']):,}", f"{int(r['n_obs']):,}", f"{int(r['n_long']):,}",
            f"{num(q['curvature'], pre=4, half_up=True)} ({num(q['curv_lo'], pre=4, half_up=True)} to "
            f"{num(q['curv_hi'], pre=4, half_up=True)})", pval(q["curv_p"])])
    write(rows, paths.tables / "ExtDataTable1.csv")


if __name__ == "__main__":
    main()
