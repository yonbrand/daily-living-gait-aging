"""Supplementary Table 4: cross-validated discrimination for mortality (MAP, NHANES)
and the three incident outcomes (MAP). Per row: c of the covariate model and with the
measure, both carrying the full adjustment set, the increment with its bootstrap 95%
CI, BH q < 0.05 within each outcome and cohort, and the Schoenfeld p of the measure.
Rows within a block run from the hazard ratio furthest below 1, joint models last;
F3 rows are not printed.

Reads results/map_mortality, results/map_incident (confirmed onset) and
results/nhanes_mortality/aging_survival_levels.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dlgait.config import load_paths
from display.tables._outcomes import OUTCOMES, bh, dec, write

LABEL = {"GSI": "Global Sensor Index", "MI": "DLGI",
         "L1": "F1 performance", "L2": "F2 gait quantity",
         "L3": "F3 within-bout variability", "L4": "F4 bout-to-bout variability",
         "L5": "F5 distributional structure and stability",
         "PA": "Physical activity", "SLEEP": "Sleep",
         "CIRC": "Circadian rest-activity rhythm",
         "ALLDOM": "All eight measures (joint)", "ALL": "All gait facets (joint)"}
NOT_PRINTED = {"L3"}


def _ordered(d):
    """Hazard ratio furthest below 1 first, joint models (no HR) last."""
    d = d.assign(_s=-np.log(d["HR"].astype(float)))
    d = d.sort_values("_s", ascending=True, na_position="first").reset_index(drop=True)
    return d.iloc[::-1]


def _rows(d, outcome, cohort):
    out = []
    for r in _ordered(d).itertuples():
        if r.key in NOT_PRINTED:
            continue
        ph = ("" if not np.isfinite(r.ph_p)
              else "<0.001" if r.ph_p < 0.001 else f"{r.ph_p:.3f}")
        out.append([outcome, cohort, LABEL[r.key], f"{int(r.n):,}", f"{int(r.events):,}",
                    f"{r.c_base:.2f}", f"{r.c_full:.2f}",
                    f"{dec(r.dc)} ({dec(r.dc_lo)} to {dec(r.dc_hi)})",
                    "yes" if r.star else "no", ph])
    return out


def _map(d):
    return pd.DataFrame({"key": d["key"], "HR": d["HR"], "n": d["n"],
                         "events": d["events"], "c_base": d["cv_adj_cov_c_index"],
                         "c_full": d["cv_adj_c_index"], "dc": d["delta_c_meas"],
                         "dc_lo": d["dcm_lo"], "dc_hi": d["dcm_hi"],
                         "star": d["q_dcm"].notna() & (d["q_dcm"] < 0.05),
                         "ph_p": d["ph_p"]})


def _nhanes(d):
    q = pd.Series(np.nan, index=d.index)
    m = d["dcm_p"].notna()
    q[m] = bh(d.loc[m, "dcm_p"])
    return pd.DataFrame({"key": d["metric"], "HR": d["hr_per_sd"], "n": d["n"],
                         "events": d["deaths"], "c_base": d["c_adj_base"],
                         "c_full": d["c_adj_full"], "dc": d["delta_c_meas"],
                         "dc_lo": d["dcm_lo"], "dc_hi": d["dcm_hi"],
                         "star": q.notna() & (q < 0.05),
                         "ph_p": d["ph_p"] if "ph_p" in d else np.nan})


def main(paths=None):
    paths = paths or load_paths()
    mort = pd.read_csv(paths.results / "map_mortality" / "mortality_forest.csv")
    inc = pd.read_csv(paths.results / "map_incident" / "incident_cox_confirmed.csv")
    nh = pd.read_csv(paths.results / "nhanes_mortality" / "aging_survival_levels.csv")
    out = [["Outcome", "Cohort", "Measure", "n", "Events", "c, covariates only",
            "c, with measure", "Change in c (95% CI)", "q < 0.05", "Schoenfeld P"]]
    out += _rows(_map(mort), "All-cause mortality", "MAP")
    out += _rows(_nhanes(nh), "All-cause mortality", "NHANES 2011-2014")
    for oc, lab in OUTCOMES[1:]:
        out += _rows(_map(inc[inc["outcome"] == oc].reset_index(drop=True)), lab, "MAP")
    write(out, paths.tables / "TableS4.csv")


if __name__ == "__main__":
    main()
