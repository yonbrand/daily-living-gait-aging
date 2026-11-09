"""MAP incident parkinsonism, mobility disability and cognitive impairment.

Per outcome, one common sample: participants observed free of the outcome at the
evaluation coinciding with their first recording, with later follow-up, and complete
on every score and covariate. Each block, the DLGI, the GSI and two joint models are
fit with age, sex, education, season, wear days and device. Onset is dated by the
'confirmed' rule (primary) or the 'first' rule (sensitivity, Supplementary Table 15);
the at-risk set is the same under both.

Writes results/map_incident/incident_cox_<rule>.csv for rule in (confirmed, first).
BH q of the HRs (q_bh) and of the bootstrap increments (q_dc, q_dcm) are taken within
each outcome over the rows shown.

    python -m analyses.map_incident
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from dlgait.cohorts.map import load_visits
from dlgait.columns import AGE_COL, COVARS, DEVICE_COL, ID_COL
from dlgait.config import load_paths
from dlgait.outcomes.cox import fit_joint, fit_predictor
from dlgait.outcomes.scores import COV, PREDICTORS, prepare_base, raw_col
from dlgait.outcomes.survival import INCIDENT_OUTCOMES, ONSET_RULES, incident_sample

JOINTS = {"ALL": ["L1", "L2", "L3", "L4", "L5"],
          "ALLDOM": ["L1", "L2", "L3", "L4", "L5", "PA", "SLEEP", "CIRC"]}


def load_cohort(paths):
    """Visit table with season, rows missing id, age, sex, education or device dropped."""
    from dlgait.cohorts.map import attach_season
    df = pd.read_csv(paths.map.visits, low_memory=False)
    df = df.dropna(subset=[ID_COL, AGE_COL] + COVARS + [DEVICE_COL]).copy()
    return attach_season(df, paths)


def fit_outcome(pb, df, outcome, rule, joints=JOINTS):
    fixed, diag = incident_sample(pb, df, outcome, rule)
    rows = []
    for key, zcol, _ in PREDICTORS:
        r = fit_predictor(fixed, raw_col(key), zcol, COV, pb.wrist_extra)
        rows.append({"outcome": outcome, "key": key,
                     **(r if r is not None else {"n": 0, "events": 0})})
    for key, blocks in joints.items():
        r = fit_joint(fixed, [raw_col(b) for b in blocks],
                      [f"pc_{b}_z" for b in blocks], COV, pb.wrist_extra)
        if r is not None:
            rows.append({"outcome": outcome, "key": key, **r})
    print(f"  [{outcome}] {diag['n_fixed']} at risk, {diag['events_fixed']} events")
    return pd.DataFrame(rows)


def add_q(res):
    for c in ("q_bh", "q_lr", "q_dc", "q_dcm"):
        res[c] = np.nan
    for _, g in res.groupby("outcome"):
        m = g["p"].notna()
        if m.any():
            res.loc[g.index[m], "q_bh"] = multipletests(g.loc[m, "p"], method="fdr_bh")[1]
        for src, dst in (("lr_p", "q_lr"), ("dc_p", "q_dc"), ("dcm_p", "q_dcm")):
            m = g[src].notna()
            if m.any():
                res.loc[g.index[m], dst] = multipletests(g.loc[m, src],
                                                         method="fdr_bh")[1]
    return res


def run(paths, rule, df=None, pb=None):
    if df is None:
        df = load_cohort(paths)
    if pb is None:
        pb = prepare_base(df, paths)
    res = pd.concat([fit_outcome(pb, df, oc, rule) for oc in INCIDENT_OUTCOMES],
                    ignore_index=True)
    res = add_q(res)
    res["onset_rule"] = rule
    return res


def main(paths=None, rules=ONSET_RULES):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "map_incident"
    out.mkdir(parents=True, exist_ok=True)
    df = load_cohort(paths)
    pb = prepare_base(df, paths)
    for rule in rules:
        print(f"[incident] onset rule: {rule}")
        res = run(paths, rule, df, pb)
        res.to_csv(out / f"incident_cox_{rule}.csv", index=False)
        print(f"[out] {out / f'incident_cox_{rule}.csv'}")


if __name__ == "__main__":
    main()
