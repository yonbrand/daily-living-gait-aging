"""Supplementary Table 10: pairwise differences between NHANES breakpoint ages, sorted
by P. Reads results/nhanes_decline_onset/breakpoint_diff.csv. P below 0.01 prints
"<0.01" (the bootstrap resolution); Holm P at 2 dp."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from display.tables._format import write
from display.tables._onset_format import LABEL, pfmt, signed

HEADER = ["Measure A", "Measure B", "Breakpoint A", "Breakpoint B",
          "Difference (years)", "95% CI", "P", "P (Holm)"]


def main(paths=None):
    paths = paths or load_paths()
    p = pd.read_csv(paths.results / "nhanes_decline_onset" / "breakpoint_diff.csv")
    p = p.sort_values("p").reset_index(drop=True)
    rows = [HEADER]
    for _, r in p.iterrows():
        rows.append([LABEL[r["level_i"]], LABEL[r["level_j"]], f"{r['bp_i']:.0f}",
                     f"{r['bp_j']:.0f}", signed(r["diff_point"], zero_sign=False),
                     f"{signed(r['ci_lo'], False)} to {signed(r['ci_hi'], False)}",
                     "<0.01" if r["p"] < 0.01 else pfmt(r["p"]),
                     f"{r['p_holm_all']:.2f}"])
    write(rows, paths.tables / "TableS10.csv")


if __name__ == "__main__":
    main()
