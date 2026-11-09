"""Supplementary Table 12: super movers versus age peers at the qualifying visit and in
annual change (results/supermovers). Parkinsonian signs and mobility disability are
printed on their original scales (higher = worse), i.e. with the sign of the analysis
orientation reversed."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd  # noqa: E402

from dlgait.clinic.fmt import fmt_p, write_table  # noqa: E402
from dlgait.config import load_paths  # noqa: E402
from dlgait.supermovers import FIG_ORDER  # noqa: E402

WRIST = {"L1": ("F1 performance", "Gait facet"),
         "L2": ("F2 gait quantity", "Gait facet"),
         "L3": ("F3 within-bout variability", "Gait facet"),
         "L4": ("F4 bout-to-bout variability", "Gait facet"),
         "L5": ("F5 distributional structure and stability", "Gait facet"),
         "PA": ("Physical activity", "Non-gait measure"),
         "SLEEP": ("Sleep", "Non-gait measure"),
         "CIRC": ("Circadian rest-activity rhythm", "Non-gait measure"),
         "MI": ("DLGI (weighted F1-F5)", "Summary index"),
         "GSI": ("Global Sensor Index (all eight measures)", "Summary index")}
CLINICAL = {"cogn_global": "Global cognition",
            "parksc": "Parkinsonian signs (higher = worse)",
            "rosbsum": "Mobility disability (higher = worse)"}


def _ci(lo, hi, dp):
    return f"{lo:+.{dp}f} to {hi:+.{dp}f}"


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "supermovers"
    sl = pd.read_csv(res / "slopes.csv").set_index("key")
    cl = pd.read_csv(res / "clinical_slopes.csv").set_index("outcome")
    n_super = int(pd.read_csv(res / "cohort.csv")["n_super"].iloc[0])
    rows = [["Measure", "Category", "N", "Super movers", "Difference at qualifying visit",
             "95% CI", "P value", "Difference in annual change", "95% CI", "P value"]]
    for key in FIG_ORDER:
        r = sl.loc[key]
        name, cat = WRIST[key]
        rows.append([name, cat, str(int(r["n_subj"])), str(n_super),
                     f"{r['entry_diff']:+.2f}", _ci(r["entry_ci_lo"], r["entry_ci_hi"], 2),
                     fmt_p(r["entry_p"]), f"{r['entry_slope_diff']:+.3f}",
                     _ci(r["entry_slope_ci_lo"], r["entry_slope_ci_hi"], 3),
                     fmt_p(r["entry_slope_p"])])
    for col, name in CLINICAL.items():
        r = cl.loc[col]
        s = float(r["sign"])          # back to the original scale
        lo, hi = sorted([s * r["ci_lo"], s * r["ci_hi"]])
        slo, shi = sorted([s * r["slope_lo"], s * r["slope_hi"]])
        rows.append([name, "Clinical", str(int(r["n_subj"])), str(int(r["n_super"])),
                     f"{s * r['diff']:+.2f}", _ci(lo, hi, 2), fmt_p(r["p"]),
                     f"{s * r['slope_diff']:+.3f}", _ci(slo, shi, 3), fmt_p(r["slope_p"])])
    write_table(rows, paths.tables / "TableS12.csv")


if __name__ == "__main__":
    main()
