"""Supplementary Table 6: correlation of the gait facets and the DLGI with clinic gait
speed (from results/clinic_comparison/clinic_corr.csv)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd  # noqa: E402

from dlgait.clinic.fmt import write_table  # noqa: E402
from dlgait.config import load_paths  # noqa: E402

NAMES = {"L1": "Typical performance", "L2": "Gait quantity",
         "L3": "Within-bout variability", "L4": "Bout-to-bout variability",
         "L5": "Distributional structure and stability", "MI": "DLGI"}


def main(paths=None):
    paths = paths or load_paths()
    c = pd.read_csv(paths.results / "clinic_comparison" / "clinic_corr.csv").set_index("key")
    rows = [["Measure", "n", "Pearson r", "Partial r (age, sex, education)"]]
    for k, name in NAMES.items():
        r = c.loc[k]
        rows.append([name, str(int(r["n"])), f"{r['pearson_r']:.2f}",
                     f"{r['partial_r_age_sex_educ']:.2f}"])
    write_table(rows, paths.tables / "TableS6.csv")


if __name__ == "__main__":
    main()
