"""Shared writer for Table 3 and Supplementary Table S14 (NHANES mortality hazard
ratios, BH-FDR across all ten blocks carrying a hazard ratio)."""
from __future__ import annotations

import pandas as pd

from dlgait.nhanes_analyses.survival import bh

NAME = {"L1": "F1  typical performance", "L2": "F2  gait quantity",
        "L3": "F3  within-bout variability", "L4": "F4  bout-to-bout variability",
        "L5": "F5  distributional structure and stability", "MI": "DLGI",
        "PA": "Physical activity", "SLEEP": "Sleep",
        "CIRC": "Circadian rest-activity rhythm", "GSI": "Global Sensor Index"}


def cell(hr, lo, hi, q):
    star = "*" if q < 0.05 else ""
    return "%.2f (%.2f\u2013%.2f)%s" % (hr, lo, hi, star)


def table_rows(paths, keys):
    m = pd.read_csv(paths.results / "nhanes_mortality" / "aging_survival_levels.csv")
    hr = m[m["hr_per_sd"].notna()].copy()
    hr["q_bh"] = bh(hr["hr_p"].values)
    hr = hr.set_index("metric")
    first = m.iloc[0]
    rows = [["Measure", f"NHANES (n = {int(first['n']):,}, {int(first['deaths'])} deaths)"]]
    for k in keys:
        r = hr.loc[k]
        rows.append([NAME[k], cell(r["hr_per_sd"], r["hr_lo"], r["hr_hi"], r["q_bh"])])
    return rows
