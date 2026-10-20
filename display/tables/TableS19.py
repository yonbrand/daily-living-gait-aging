"""Supplementary Table 19: hazard ratios within three follow-up periods. Reads
results/ph_timesplit/ph_timesplit_cox.csv."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from display.tables._outcomes import OUTCOMES, pval, write

ROWS = [("MI", "DLGI"), ("L1", "Typical performance"), ("L2", "Gait quantity"),
        ("L3", "Within-bout variability"), ("L4", "Bout-to-bout variability"),
        ("L5", "Distributional structure and stability")]


def main(paths=None):
    paths = paths or load_paths()
    d = pd.read_csv(paths.results / "ph_timesplit" / "ph_timesplit_cox.csv")
    d = d.set_index(["outcome", "key"])
    out = [["Outcome", "Measure", "Overall HR", "HR, early period", "HR, middle period",
            "HR, late period", "P (q) for equality"]]
    for _, lab in OUTCOMES:
        for k, name in ROWS:
            r = d.loc[(lab, k)]
            per = ["%.2f (%.2f–%.2f)" % (r[f"HR_p{p}"], r[f"lo_p{p}"], r[f"hi_p{p}"])
                   for p in range(3)]
            out.append([lab, name, f"{r['HR_overall']:.2f}", *per,
                        f"{pval(r['p_equal'])} ({pval(r['q_equal'])})"])
    write(out, paths.tables / "TableS19.csv")


if __name__ == "__main__":
    main()
