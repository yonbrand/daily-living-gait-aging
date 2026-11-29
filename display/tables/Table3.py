"""Table 3: daily-living gait and all-cause mortality in NHANES, ages 50 and over.
Reads results/nhanes_mortality/aging_survival_levels.csv."""
from __future__ import annotations

from dlgait.config import load_paths
from display.labels import REPORTED_ORDER
from display.tables._format import write
from display.tables._nhanes_mortality import table_rows


def main(paths=None):
    paths = paths or load_paths()
    write(table_rows(paths, REPORTED_ORDER), paths.tables / "Table3.csv")


if __name__ == "__main__":
    main()
