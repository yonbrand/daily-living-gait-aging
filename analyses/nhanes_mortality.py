"""NHANES all-cause mortality per block, ages 50 and over (Table 3, Supplementary
Table 11). Writes results/nhanes_mortality/aging_survival_levels.csv.

    python -m analyses.nhanes_mortality
"""
from __future__ import annotations

import warnings

from dlgait.config import load_paths
from dlgait.nhanes_analyses.survival import mortality_table


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "nhanes_mortality"
    out.mkdir(parents=True, exist_ok=True)
    tbl = mortality_table(paths)
    tbl.to_csv(out / "aging_survival_levels.csv", index=False)
    print(tbl[["rank", "metric", "n", "deaths", "hr_per_sd", "hr_lo", "hr_hi", "hr_p"]])
    return tbl


if __name__ == "__main__":
    main()
