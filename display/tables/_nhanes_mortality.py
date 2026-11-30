"""Writer for Table 3 (NHANES mortality hazard ratios, BH-FDR across the tests of the
table)."""
from __future__ import annotations

import pandas as pd

from dlgait.nhanes_analyses.survival import bh
from display.labels import flabel


def cell(hr, lo, hi, q):
    star = "*" if q < 0.05 else ""
    return "%.2f (%.2f\u2013%.2f)%s" % (hr, lo, hi, star)


def table_rows(paths, keys):
    m = pd.read_csv(paths.results / "nhanes_mortality" / "aging_survival_levels.csv")
    hr = m[m["hr_per_sd"].notna()].set_index("metric").loc[keys].copy()
    hr["q_bh"] = bh(hr["hr_p"].values)
    first = m.iloc[0]
    rows = [["Measure", f"NHANES (n = {int(first['n']):,}, {int(first['deaths'])} deaths)"]]
    for k, r in hr.iterrows():
        rows.append([flabel(k), cell(r["hr_per_sd"], r["hr_lo"], r["hr_hi"], r["q_bh"])])
    return rows
