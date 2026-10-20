"""MAP all-cause mortality: every block, the DLGI, the GSI and two joint models.

Sample: participants scorable on all eight blocks (n = 922, 299 deaths). Each measure
is a first-recording PC1 z-scored on the scored frame; Cox models adjust for age, sex,
education, recording season, wear days and device. Cross-validated c is reported over
age, sex and education (delta_c) and over the full adjustment set (delta_c_meas).

Writes results/map_mortality/mortality_forest.csv (one row per measure or joint model,
with the BH q of the HR over the single-measure rows and of the bootstrap increment).

    python -m analyses.map_mortality
"""
from __future__ import annotations

import warnings

import pandas as pd
from statsmodels.stats.multitest import multipletests

from dlgait.cohorts.map import load_visits
from dlgait.columns import COVARS
from dlgait.config import load_paths
from dlgait.facets import resolve_facets
from dlgait.outcomes.cox import fit_joint, fit_predictor
from dlgait.outcomes.scores import MORT_Z, mortality_score_frame

ROWS = ["MI", "L1", "L2", "L3", "L4", "L5", "PA", "SLEEP", "CIRC", "GSI"]
JOINTS = {"ALL": ["L1", "L2", "L3", "L4", "L5"],
          "ALLDOM": ["L1", "L2", "L3", "L4", "L5", "PA", "SLEEP", "CIRC"]}
DEMOG = ["base_age_c", *COVARS]


def build(paths, radc_long=None):
    """(frame, extra_cov). `radc_long` overrides the censoring source (sensitivity)."""
    df = load_visits(paths)
    facets = resolve_facets(df, verbose=False)
    if radc_long is not None:
        from dataclasses import replace
        paths = replace(paths, map=replace(paths.map, radc_long_followup=radc_long))
    return mortality_score_frame(df, paths, facets)


def fit_all(frame, extra, joints=JOINTS):
    frame = frame.rename(columns={"followup": "_time", "died": "_event"})
    rows = []
    for k in ROWS:
        z = MORT_Z[k]
        sub = frame[["_time", "_event", z] + DEMOG + extra].dropna()
        r = fit_predictor(sub, z, z, DEMOG, extra, standardize=False)
        if r is not None:
            rows.append({"key": k, **r})
    for key, blocks in joints.items():
        zc = [MORT_Z[b] for b in blocks]
        sub = frame[["_time", "_event"] + zc + DEMOG + extra].dropna()
        r = fit_joint(sub, zc, zc, DEMOG, extra, standardize=False)
        if r is not None:
            rows.append({"key": key, **r})
    res = pd.DataFrame(rows)
    for src, dst in (("p", "q_bh"), ("lr_p", "q_lr"), ("dc_p", "q_dc"), ("dcm_p", "q_dcm")):
        m = res[src].notna()
        res[dst] = float("nan")
        res.loc[m, dst] = multipletests(res.loc[m, src], method="fdr_bh")[1]
    res["mean_age"] = float(frame["first_age"].mean())
    res["mean_fu_years"] = float(frame["_time"].mean())
    return res


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    frame, extra = build(paths)
    print(f"[mortality] n={len(frame)}, deaths={int(frame['died'].sum())}")
    res = fit_all(frame, extra)
    out = paths.results / "map_mortality"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "mortality_forest.csv", index=False)
    print(f"[out] {out / 'mortality_forest.csv'}")
    return res


if __name__ == "__main__":
    main()
