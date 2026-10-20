"""Survival frames for the clinic-speed comparison and the clinical-utility analyses.

Baseline = each participant's first wrist recording. Mortality follow-up runs to death,
or for survivors to the later of the last recording and the last annual clinical
evaluation. Incident outcomes are read from the annual RADC clinical panel: a participant
must be observed and outcome-free at the evaluation coinciding with the baseline
recording, and onset is the first positive that is confirmed at the next evaluation (or
is the last evaluation). Harrell's c is 5-fold cross-validated on pooled out-of-fold
risk scores; changes in c carry a subject bootstrap with the out-of-fold predictions
held fixed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dlgait.columns import AGE_COL, CLINIC_REF, COVARS, DEVICE_COL, ID_COL, SEASON_COLS, WEAR_COL
from dlgait.facets import (DLGI_WEIGHTS, DOMAINS, FACETS, GSI_WEIGHTS, attach_domain_scores,
                           baseline_pc1, resolve_facets)
# Cox fits and cross-validated discrimination are shared with the outcome analyses.
from dlgait.outcomes.cox import (boot_delta_c, c_from_risk, cv_oof_risk,  # noqa: F401
                                 delta_c_row, ph_p)
from dlgait.outcomes.cox import fit_cox as cox  # noqa: F401

DEATH_COL = "age_death"
COV = ["base_age_c", "msex", "educ"]
# predictor keys carried on the baseline frame, in the order the original fit them
PREDICTOR_KEYS = ["MI", "GSI", *FACETS, *DOMAINS]
INCIDENT_OUTCOMES = ["mobility_disability_binary", "cognitive_impairment", "parkinsonism_yn"]


# --------------------------------------------------------------------------- #
# RADC annual clinical panel
# --------------------------------------------------------------------------- #
_PANEL = {}


def _read_panel(path):
    if path not in _PANEL:
        _PANEL[path] = pd.read_excel(path)
    return _PANEL[path]


def clinical_panel(df, path):
    """Annual clinical evaluations of the cohort with age at visit and the binary
    outcomes. Age = age_bl + fu_year, age_bl = median(age_at_visit - fu_year)."""
    long = _read_panel(path).copy()
    long = long[long[ID_COL].isin(set(df[ID_COL]))]
    age_bl = (df[AGE_COL] - df["fu_year"]).groupby(df[ID_COL]).median()
    long[AGE_COL] = long[ID_COL].map(age_bl) + long["fu_year"]
    long["mobility_disability_binary"] = (long["rosbsum"] > 0).astype(float).where(
        long["rosbsum"].notna())
    long["cognitive_impairment"] = (long["dcfdx"] > 1).astype(float).where(
        long["dcfdx"].notna())
    long = long.dropna(subset=[AGE_COL])
    keep = [c for c in INCIDENT_OUTCOMES if c in long.columns]
    return long[[ID_COL, AGE_COL, "fu_year"] + keep]


def last_clinical_age(df, path):
    """Age at each participant's last annual clinical evaluation."""
    last_fu = _read_panel(path).groupby(ID_COL)["fu_year"].max()
    age_bl = (df[AGE_COL] - df["fu_year"]).groupby(df[ID_COL]).median()
    return (age_bl + last_fu.reindex(age_bl.index)).dropna()


def mortality_survival(df, panel_path):
    """Per-participant (_time, _event) for all-cause mortality from the first recording."""
    g = df.sort_values([ID_COL, AGE_COL]).groupby(ID_COL)
    first_age = g[AGE_COL].first()
    last_age = g[AGE_COL].max()
    last_clin = last_clinical_age(df, panel_path)
    last_age = pd.Series(np.fmax(last_age, last_clin.reindex(last_age.index)),
                         index=last_age.index).fillna(last_age)
    death_age = g[DEATH_COL].max()
    died = death_age.notna()
    exit_age = death_age.where(died, last_age)
    out = pd.DataFrame({"_event": died.astype(int), "_time": exit_age - first_age})
    out = out[~(died & (death_age < first_age))]
    return out[out["_time"] > 0]


def onset_index(v):
    """First positive that is still positive at the next evaluation, or is the last."""
    idx = np.where(v == 1)[0]
    for i in idx:
        if i == len(v) - 1 or v[i + 1] == 1:
            return int(i)
    return None


def build_incident(df, oc, panel):
    """Per-participant (_time, _event) for incident `oc`, outcome-free at baseline."""
    src = panel if oc in panel.columns else df
    base_age = df.sort_values([ID_COL, AGE_COL]).groupby(ID_COL)[AGE_COL].first()
    d = src.sort_values([ID_COL, AGE_COL])
    rows = []
    for pid, g in d.groupby(ID_COL):
        if pid not in base_age.index:
            continue
        b = float(base_age.loc[pid])
        a = g[AGE_COL].to_numpy(dtype=float)
        v = g[oc].to_numpy(dtype=float)
        ok = ~np.isnan(v)
        a, v = a[ok], v[ok]
        at_base = np.isclose(a, b, atol=0.5)
        if not at_base.any() or v[at_base][0] != 0:
            continue
        post = a > b + 0.5
        if not post.any():
            continue
        ap, vp = a[post], v[post]
        i = onset_index(vp)
        t, ev = (ap[i] - b, 1) if i is not None else (ap[-1] - b, 0)
        if t <= 0:
            continue
        rows.append((pid, t, ev))
    return pd.DataFrame(rows, columns=[ID_COL, "_time", "_event"]).set_index(ID_COL)


# --------------------------------------------------------------------------- #
# baseline predictor frame
# --------------------------------------------------------------------------- #
def _z(r):
    sd = r.std()
    return (r - r.mean()) / (sd if sd and np.isfinite(sd) else 1.0)


def build_base(df):
    """One row per participant at the first recording: covariates, the raw baseline
    scores pc_<key>_raw (facets, domains, DLGI, GSI) and the first-recording device."""
    order = df.sort_values([ID_COL, AGE_COL])
    first = order.groupby(ID_COL).head(1).set_index(ID_COL).copy()
    first["first_age"] = first[AGE_COL]
    base = first[first[COVARS + ["first_age"]].notna().all(axis=1)].copy()
    base["base_age_c"] = base["first_age"] - base["first_age"].mean()

    facets = resolve_facets(df, verbose=False)
    first_idx = order.groupby(ID_COL).head(1).index
    ids = df.loc[first_idx, ID_COL].values
    for key, cols in facets.items():
        s = baseline_pc1(df, cols, orient_ref=CLINIC_REF)
        bs = s.loc[first_idx]
        bs.index = ids
        base[f"pc_{key}_raw"] = bs.reindex(base.index)
    present = [k for k in FACETS if f"pc_{k}_raw" in base.columns]
    acc = 0.0
    for k in present:
        acc = acc + DLGI_WEIGHTS[k] * _z(base[f"pc_{k}_raw"])
    base["pc_MI_raw"] = acc / sum(DLGI_WEIGHTS[k] for k in present)
    dom, dom_present = attach_domain_scores(df, verbose=False)
    for k in dom_present:
        ds = dom[f"pc_{k}"].loc[first_idx]
        ds.index = ids
        base[f"pc_{k}_raw"] = ds.reindex(base.index)
    gsi = [k for k in GSI_WEIGHTS if f"pc_{k}_raw" in base.columns]
    acc = 0.0
    for k in gsi:
        acc = acc + GSI_WEIGHTS[k] * _z(base[f"pc_{k}_raw"])
    base["pc_GSI_raw"] = acc / sum(GSI_WEIGHTS[k] for k in gsi)
    base[DEVICE_COL] = order.groupby(ID_COL).head(1).set_index(ID_COL)[DEVICE_COL].reindex(
        base.index)
    return base


class OutcomeData:
    """The baseline frame, wrist recording covariates and clinical panel shared by every
    survival model (the original's prepare_base)."""

    def __init__(self, df, panel_path):
        self.df = df
        self.panel_path = panel_path
        self.panel = clinical_panel(df, panel_path)
        base = build_base(df)
        dev = pd.get_dummies(base[DEVICE_COL].astype("category"), prefix="dev",
                             drop_first=True).astype(float)
        for c in dev.columns:
            base[c] = dev[c].values
        self.wrist_extra = list(SEASON_COLS) + [WEAR_COL] + list(dev.columns)
        self.raw_cols = [f"pc_{k}_raw" for k in PREDICTOR_KEYS
                         if f"pc_{k}_raw" in base.columns]
        self.base = base
        self.fit_base = base[self.raw_cols + COV + self.wrist_extra].copy()

    @property
    def required(self):
        return self.raw_cols + COV + self.wrist_extra

    def mortality(self):
        surv = mortality_survival(self.df, self.panel_path)
        m = self.fit_base.join(surv, how="inner").dropna(subset=self.required)
        return m[m["_event"].notna()]

    def incident(self, oc):
        inc = build_incident(self.df, oc, self.panel)
        if inc.empty:
            return None
        return inc.join(self.fit_base, how="inner").dropna(subset=self.required).copy()

