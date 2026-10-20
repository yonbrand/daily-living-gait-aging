"""Table 1: baseline characteristics of MAP and NHANES. Reads
results/table1/characteristics.csv."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from display.tables._format import write


def main(paths=None):
    paths = paths or load_paths()
    t = pd.read_csv(paths.results / "table1" / "characteristics.csv")
    t = t.set_index(["cohort", "item"])

    def msd(c, item, dp=1):
        r = t.loc[(c, item)]
        return f"{r['mean']:.{dp}f} ({r['sd']:.{dp}f})"

    def cnt(c, item, dp=0):
        r = t.loc[(c, item)]
        return f"{int(r['count']):,} ({r['percent']:.{dp}f}%)"

    n_map = int(t.loc[("MAP", "age"), "n"])
    n_nh = int(t.loc[("NHANES", "age"), "n"])
    age_rng = {c: f"{t.loc[(c, 'age'), 'min']:.0f} to {t.loc[(c, 'age'), 'max']:.0f}"
               for c in ("MAP", "NHANES")}
    rows = [
        ["Characteristic", f"MAP (n = {n_map:,})", f"NHANES (n = {n_nh:,})"],
        ["Age at baseline, years", msd("MAP", "age"), msd("NHANES", "age")],
        ["Age range, years", age_rng["MAP"], age_rng["NHANES"]],
        ["Sex", "", ""],
        ["Female", cnt("MAP", "female"), cnt("NHANES", "female")],
        ["Male", cnt("MAP", "male"), cnt("NHANES", "male")],
        ["Race and ethnicity", "", ""],
        ["Non-Latino White", cnt("MAP", "race_white", 1), cnt("NHANES", "race_white", 1)],
        ["Non-Latino Black", cnt("MAP", "race_black", 1), cnt("NHANES", "race_black", 1)],
        ["Hispanic", "not recorded", cnt("NHANES", "race_hispanic", 1)],
        ["Asian", cnt("MAP", "race_asian", 1), cnt("NHANES", "race_asian", 1)],
        ["Other", cnt("MAP", "race_other", 1), cnt("NHANES", "race_other", 1)],
        ["Years of education", msd("MAP", "educ"), msd("NHANES", "educ")],
        ["Clinical characteristics", "", ""],
        ["Body-mass index, kg/m2", msd("MAP", "bmi"), msd("NHANES", "bmi")],
        ["In-clinic gait speed over 8 feet, m/s", msd("MAP", "gait_speed", 2), "not measured"],
        ["MMSE, 0-30", msd("MAP", "mmse"), "not measured"],
        ["Global cognition, z score", msd("MAP", "cogn_global", 2), "not measured"],
        ["Parkinsonism", cnt("MAP", "parkinsonism"), "not measured"],
        ["Dementia", cnt("MAP", "dementia"), "not measured"],
        ["Recordings per participant",
         f"{t.loc[('MAP', 'recordings_per_participant'), 'mean']:.1f}",
         f"{t.loc[('NHANES', 'recordings_per_participant'), 'mean']:.0f}"],
    ]
    write(rows, paths.tables / "Table1.csv")


if __name__ == "__main__":
    main()
