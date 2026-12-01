"""Follow-up, events and analysis samples for mortality and the incident outcomes.

Time origin is each participant's first wrist recording. Mortality: decedents exit at
age at death; survivors are censored at the later of their last wrist recording and
their last annual clinical evaluation (RADC visit dump). Incident outcomes are read from
the annual clinical panel among participants observed free of the outcome at the
evaluation coinciding with their first recording.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dlgait.cohorts.map import evaluated_visits
from dlgait.columns import AGE_COL, COVARS, ID_COL

DEATH_COL = "age_death"
ONSET_RULES = ("confirmed", "first")
# The three incident outcomes the manuscript reports.
INCIDENT_OUTCOMES = ["parkinsonism_yn", "mobility_disability_binary",
                     "cognitive_impairment"]

_XLSX_CACHE: dict = {}


def _read_long(path):
    key = str(path)
    if key not in _XLSX_CACHE:
        _XLSX_CACHE[key] = pd.read_excel(path)
    return _XLSX_CACHE[key]


def _age_at_bl(df):
    """Age at the RADC baseline per participant: median(age_at_visit - fu_year)."""
    return (df[AGE_COL] - df["fu_year"]).groupby(df[ID_COL]).median()


def last_clinical_age(df, radc_long):
    """Age at each participant's last annual clinical evaluation, indexed by ID_COL.
    Only rows holding a clinical measurement count (evaluated_visits)."""
    long = evaluated_visits(_read_long(radc_long))
    last_fu = long.groupby(ID_COL)["fu_year"].max()
    age_bl = _age_at_bl(df)
    return (age_bl + last_fu.reindex(age_bl.index)).dropna()


def mortality_frame(df, radc_long):
    """One row per participant (first recording) with first_age, last_age, died,
    exit_age and followup (years since first recording). Drops participants missing a
    covariate or first age, deaths dated before the first recording, and non-positive
    follow-up."""
    df = df.sort_values([ID_COL, AGE_COL])
    first = df.groupby(ID_COL).head(1).set_index(ID_COL).copy()
    last_rec = df.groupby(ID_COL)[AGE_COL].max()
    last_clin = last_clinical_age(df, radc_long)
    last_age = np.fmax(last_rec, last_clin.reindex(last_rec.index))
    last_age = pd.Series(last_age, index=last_rec.index).fillna(last_rec)
    death_age = df.groupby(ID_COL)[DEATH_COL].max()

    first["first_age"] = first[AGE_COL]
    first["last_age"] = last_age
    first[DEATH_COL] = death_age
    first["died"] = first[DEATH_COL].notna().astype(int)
    first["exit_age"] = np.where(first["died"] == 1, first[DEATH_COL], first["last_age"])
    first["followup"] = first["exit_age"] - first["first_age"]

    bad = (first[COVARS].isna().any(axis=1) | first["first_age"].isna()
           | ((first["died"] == 1) & (first[DEATH_COL] < first["first_age"])))
    first = first[~bad]
    return first[~(first["followup"] <= 0)].copy()


def load_clinical_panel(df, radc_long):
    """Annual clinical evaluations of the cohort with the three incident outcomes.
    Age at evaluation = RADC baseline age (from the recording table) + fu_year.
    mobility disability = rosbsum > 0; cognitive impairment = dcfdx > 1."""
    long = _read_long(radc_long).copy()
    long = long[long[ID_COL].isin(set(df[ID_COL]))]
    long[AGE_COL] = long[ID_COL].map(_age_at_bl(df)) + long["fu_year"]
    long["mobility_disability_binary"] = (long["rosbsum"] > 0).astype(float).where(
        long["rosbsum"].notna())
    long["cognitive_impairment"] = (long["dcfdx"] > 1).astype(float).where(
        long["dcfdx"].notna())
    names = [oc for oc in INCIDENT_OUTCOMES if oc in long.columns]
    long = long.dropna(subset=[AGE_COL])
    return long[[ID_COL, AGE_COL, "fu_year"] + names]


def onset_index(v, rule):
    """Index of onset in an ordered vector of observed 0/1 values, or None.
    'confirmed': the first positive still positive at the next evaluation, or that is
    the last evaluation. 'first': the first positive."""
    idx = np.where(v == 1)[0]
    if not len(idx):
        return None
    if rule == "first":
        return int(idx[0])
    for i in idx:
        if i == len(v) - 1 or v[i + 1] == 1:
            return int(i)
    return None


def incident_events(df, outcome, panel, rule="confirmed"):
    """Per-participant (_time, _event) for incident `outcome`. Eligible: an observed,
    outcome-free evaluation within half a year of the first recording and at least one
    later evaluation. Event = first later evaluation meeting `rule`, else censored at
    the last observed evaluation."""
    if rule not in ONSET_RULES:
        raise ValueError(f"unknown onset rule {rule!r}")
    base_age = df.sort_values([ID_COL, AGE_COL]).groupby(ID_COL)[AGE_COL].first()
    d = panel.sort_values([ID_COL, AGE_COL])
    rows = []
    for pid, g in d.groupby(ID_COL):
        if pid not in base_age.index:
            continue
        b = float(base_age.loc[pid])
        a = g[AGE_COL].to_numpy(dtype=float)
        v = g[outcome].to_numpy(dtype=float)
        ok = ~np.isnan(v)
        a, v = a[ok], v[ok]
        at_base = np.isclose(a, b, atol=0.5)
        if not at_base.any() or v[at_base][0] != 0:
            continue
        post = a > b + 0.5
        if not post.any():
            continue
        ap, vp = a[post], v[post]
        i = onset_index(vp, rule)
        t, ev = (ap[i] - b, 1) if i is not None else (ap[-1] - b, 0)
        if t <= 0:
            continue
        rows.append((pid, t, ev))
    return pd.DataFrame(rows, columns=[ID_COL, "_time", "_event"]).set_index(ID_COL)


def _required(pb):
    return pb.raw_cols + pb.cov + pb.wrist_extra


def incident_sample(pb, df, outcome, rule="confirmed"):
    """The common analysis sample for one incident outcome: incident-eligible
    participants complete on every predictor score and every covariate, joined to
    pb.frame (extra columns a caller adds to pb.frame are carried along).
    Returns (frame, diag)."""
    inc = incident_events(df, outcome, pb.panel, rule)
    if inc.empty:
        return None, {"n_incident": 0, "n_fixed": 0, "events_fixed": 0}
    d = inc.join(pb.frame, how="inner")
    fixed = d.dropna(subset=_required(pb)).copy()
    return fixed, {"n_incident": int(len(d)), "n_fixed": int(len(fixed)),
                   "events_fixed": int(fixed["_event"].sum())}


def mortality_sample(pb, df, radc_long):
    """The mortality analysis sample on the predictor base pb (time since first
    recording), complete on every predictor score and covariate."""
    mf = mortality_frame(df, radc_long)
    surv = pd.DataFrame({"_event": mf["died"], "_time": mf["followup"]})
    return pb.frame.join(surv, how="inner").dropna(subset=_required(pb))
