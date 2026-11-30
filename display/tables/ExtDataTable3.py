"""Extended Data Table 3: NHANES breakpoint ages per block, with the sex-stratified
onsets. Reads results/nhanes_decline_onset/level_age_trajectory.csv and
breakpoint_sex.csv."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from display.tables._format import num, write
from display.tables._onset_format import ROWS, pfmt, signed

HEADER = ["Facet or measure", "Slope before breakpoint (SD per year)",
          "Breakpoint age (years)", "95% CI", "Slope after breakpoint (SD per year)",
          "Delta AIC vs linear", "Breakpoint identifiable", "N",
          "Breakpoint in men (years)", "Breakpoint in women (years)",
          "Men - women (95% CI), P"]


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "nhanes_decline_onset"
    d = pd.read_csv(res / "level_age_trajectory.csv").set_index("level")
    sx = pd.read_csv(res / "breakpoint_sex.csv").set_index("measure")
    rows = [HEADER]
    for k, lab in ROWS:
        r, s = d.loc[k], sx.loc[k]
        rows.append([
            lab, num(r["slope_before"], 3, pre=4, half_up=True), f"{r['breakpoint']:.0f}",
            f"{r['bp_ci_lo']:.0f} to {r['bp_ci_hi']:.0f}", num(r["slope_after"], 3, pre=4, half_up=True),
            f"{r['delta_aic']:.1f}", "yes" if bool(r["onset_identified"]) else "no",
            f"{int(r['n']):,}", f"{s['bp_men']:.0f}", f"{s['bp_women']:.0f}",
            f"{signed(s['diff_point'])} ({signed(s['diff_ci_lo'])} to "
            f"{signed(s['diff_ci_hi'])}), {pfmt(s['p'])}"])
    write(rows, paths.tables / "ExtDataTable3.csv")


if __name__ == "__main__":
    main()
