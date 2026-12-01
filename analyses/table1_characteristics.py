"""Baseline characteristics of the two cohorts (Table 1).

MAP: each participant's first recording (n = 1,023). NHANES: the common analytic sample
of the decline-onset analysis (ages 20-79, complete on all ten block scores and
covariates; n = 7,451). Writes results/table1/characteristics.csv (aggregates only):
one row per characteristic and cohort with n_available, mean/sd or count/percent.

    python -m analyses.table1_characteristics
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from dlgait.cohorts.map import load_visits
from dlgait.cohorts.nhanes import COVARS, load_map_baseline
from dlgait.columns import AGE_COL, ID_COL
from dlgait.config import load_paths
from dlgait.nhanes_analyses.onset import ANALYSIS_KEYS, MAX_AGE, lifespan_scores

# RADC race7: 1 White, 2 Black, 3 American Indian/Alaska Native, 4 Native Hawaiian/
# Pacific Islander, 5 Asian, 6 Other, 7 Unknown. MAP does not record Hispanic origin
# in this coding.
MAP_RACE = {"white": [1], "black": [2], "asian": [5], "other": [3, 4, 6]}
# NHANES RIDRETH3: 1 Mexican American, 2 Other Hispanic, 3 NH White, 4 NH Black,
# 6 NH Asian, 7 Other or multiracial.
NHANES_RACE = {"white": [3], "black": [4], "hispanic": [1, 2], "asian": [6], "other": [7]}


def _cont(cohort, name, s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return {"cohort": cohort, "item": name, "n": len(s), "mean": s.mean(), "sd": s.std(),
            "min": s.min(), "max": s.max()}


def _count(cohort, name, mask, denom):
    k = int(mask.sum())
    return {"cohort": cohort, "item": name, "n": int(denom), "count": k,
            "percent": 100.0 * k / denom}


def nhanes_sample(paths):
    """Participants of the decline-onset common sample, with their labels."""
    s = lifespan_scores(paths)
    s = s[s[AGE_COL] <= MAX_AGE]
    s = s[s[[*ANALYSIS_KEYS, AGE_COL, *COVARS]].notna().all(axis=1)]
    lab = pd.read_csv(paths.nhanes.labels).rename(columns={"seqn": ID_COL})
    return s[[ID_COL]].merge(lab, on=ID_COL, how="left")


def characteristics(paths=None):
    paths = paths or load_paths()
    rows = []
    b = load_map_baseline(paths, verbose=False)
    visits = load_visits(paths, season=False)
    n = len(b)
    rows.append(_cont("MAP", "age", b[AGE_COL]))
    rows += [_count("MAP", "female", b["msex"] == 0, n), _count("MAP", "male", b["msex"] == 1, n)]
    race = b["race7"]
    for k, codes in MAP_RACE.items():
        rows.append(_count("MAP", f"race_{k}", race.isin(codes), race.notna().sum()))
    rows.append(_cont("MAP", "educ", b["educ"]))
    rows.append(_cont("MAP", "bmi", b["bmi"]))
    rows.append(_cont("MAP", "gait_speed", b["gait_speed"]))
    rows.append(_cont("MAP", "mmse", b["cts_mmse30"]))
    rows.append(_cont("MAP", "cogn_global", b["cogn_global"]))
    for c, name in (("parkinsonism_yn", "parkinsonism"), ("dementia", "dementia")):
        v = b[c].dropna()
        rows.append(_count("MAP", name, v == 1, len(v)))
    rec = visits[visits[ID_COL].isin(b[ID_COL])]
    rows.append({"cohort": "MAP", "item": "recordings_per_participant", "n": n,
                 "mean": len(rec) / n})

    d = nhanes_sample(paths)
    n = len(d)
    rows.append(_cont("NHANES", "age", d[AGE_COL]))
    rows += [_count("NHANES", "female", d["msex"] == 0, n),
             _count("NHANES", "male", d["msex"] == 1, n)]
    race = d["ridreth3"]
    for k, codes in NHANES_RACE.items():
        rows.append(_count("NHANES", f"race_{k}", race.isin(codes), race.notna().sum()))
    rows.append(_cont("NHANES", "educ", d["educ"]))
    rows.append(_cont("NHANES", "bmi", d["bmi"]))
    rows.append({"cohort": "NHANES", "item": "recordings_per_participant", "n": n,
                 "mean": 1.0})
    return pd.DataFrame(rows)


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "table1"
    out.mkdir(parents=True, exist_ok=True)
    t = characteristics(paths)
    t.to_csv(out / "characteristics.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
