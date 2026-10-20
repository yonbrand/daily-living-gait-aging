"""Supplementary Table S14: non-gait measures, the GSI and all-cause mortality in NHANES.
Reads results/nhanes_mortality/aging_survival_levels.csv."""
from __future__ import annotations

from dlgait.config import load_paths
from display.tables._format import write
from display.tables._nhanes_mortality import table_rows


def main(paths=None):
    paths = paths or load_paths()
    write(table_rows(paths, ["PA", "SLEEP", "CIRC", "GSI"]), paths.tables / "TableS14.csv")


if __name__ == "__main__":
    main()
