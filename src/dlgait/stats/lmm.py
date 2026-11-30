"""Within-person aging models.

Each measure is put on the baseline-SD ruler (mean and SD of each participant's first
recording) and modelled as

    z ~ age_dev + age_bar + sex + education [+ C(device) + season + wear days]

with age split into its within-person deviation (age_dev) and the person mean (age_bar),
so the age_dev coefficient is the within-person rate of change in baseline SD per year.
Device, season and wear days describe the wrist recording and enter only for wrist
measures, never for the clinic walk.

Random effects follow a fallback ladder: random intercept + random age_dev slope, then
random intercept, then OLS with participant-clustered SE. Every mixed fit runs both the
lbfgs and powell optimizers and keeps the higher REML likelihood, because lbfgs can stop
at a non-stationary point on these short panels.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from dlgait.columns import (AGE_COL, CLINIC_REF, COVARS, DEVICE_COL, ID_COL,
                            SEASON_COLS, WEAR_COL)

REML_METHODS = ("lbfgs", "powell")
TAU2_FLOOR = 1e-6


def baseline_z(frame, col, sign=1.0):
    """Standardize `col` on the mean/SD of each participant's first (youngest) row in
    `frame`; None if that SD is degenerate."""
    if col not in frame.columns or ID_COL not in frame.columns:
        return None
    base = frame.sort_values(AGE_COL).groupby(ID_COL).head(1)
    mu, sd = base[col].mean(), base[col].std()
    if not (np.isfinite(sd) and sd):
        return None
    return sign * (frame[col] - mu) / sd


def device_term(df, outcome=None):
    """'+ C(device)' for a wrist measure when more than one device is present."""
    if outcome is not None and outcome == CLINIC_REF:
        return ""
    if df[DEVICE_COL].nunique() > 1:
        return "+ C(device)"
    return ""


def sensor_covars(df, outcome=None):
    """Season harmonics and wear days for a wrist measure; none for the clinic walk."""
    if outcome is not None and outcome == CLINIC_REF:
        return []
    cols = [c for c in SEASON_COLS if c in df.columns]
    if WEAR_COL in df.columns:
        cols.append(WEAR_COL)
    return cols


def _re_intercept_var(res):
    try:
        return float(np.asarray(res.cov_re)[0, 0])
    except Exception:
        return np.nan


def _re_slope_var(res):
    try:
        cov = np.asarray(res.cov_re)
        return float(cov[-1, -1]) if cov.shape[0] >= 2 else np.nan
    except Exception:
        return np.nan


def fit_mixedlm(formula, data, re_formula=None, methods=REML_METHODS):
    """REML fit with every optimizer in `methods`; returns the highest-likelihood fit
    with an interior random-intercept variance, else the last boundary fit, as
    (result, converged). (None, False) if every optimizer fails."""
    best = None
    boundary = None
    for method in methods:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                model = smf.mixedlm(formula, data, groups=data[ID_COL],
                                    re_formula=re_formula)
                fit_kw = {"maxiter": 80} if method != "lbfgs" else {}
                res = model.fit(reml=True, method=method, **fit_kw)
            except Exception:
                continue
        conv_warn = any(issubclass(w.category, ConvergenceWarning) for w in caught)
        converged = bool(getattr(res, "converged", True)) and not conv_warn
        if _re_intercept_var(res) > TAU2_FLOOR:
            llf = getattr(res, "llf", np.nan)
            key = llf if np.isfinite(llf) else -np.inf
            if best is None or key > best[0]:
                best = (key, res, converged)
            continue
        boundary = (res, converged)
    if best is not None:
        return best[1], best[2]
    if boundary is not None:
        return boundary
    return None, False


def fit_within_between(formula, sub, random_slope=True):
    """Fit `formula` down the random-effects ladder. Returns
    (result, model_type, converged), model_type in {mixedlm_rs, mixedlm, ols_cluster}."""
    if random_slope and "age_dev" in sub.columns:
        res, _ = fit_mixedlm(formula, sub, re_formula="~age_dev")
        if res is not None and "age_dev" in res.params.index:
            hard_conv = bool(getattr(res, "converged", False))
            se_ok = np.isfinite(res.bse.get("age_dev", np.nan))
            if se_ok and _re_slope_var(res) > TAU2_FLOOR:
                return res, "mixedlm_rs", hard_conv
    res, converged = fit_mixedlm(formula, sub, re_formula=None)
    if (res is not None and "age_dev" in res.params.index
            and _re_intercept_var(res) > TAU2_FLOOR):
        return res, "mixedlm", converged
    try:
        res = smf.ols(formula, sub).fit(cov_type="cluster",
                                        cov_kwds={"groups": sub[ID_COL]})
    except Exception:
        return None, None, False
    if "age_dev" not in res.params.index:
        return None, None, False
    return res, "ols_cluster", True


def fit_aging(df, outcome, adjusters=(), covars=COVARS, use_device=None,
              use_sensor=None):
    """Within-person aging slope of one measure. `adjusters` are extra columns (e.g.
    within/between parts of another measure). use_device / use_sensor = False drop the
    device term / the season and wear covariates. Returns a dict or None."""
    covars = [c for c in covars if c in df.columns]
    adjusters = [a for a in adjusters if a in df.columns]
    scov = [] if use_sensor is False else sensor_covars(df, outcome)
    need = ([outcome, AGE_COL, DEVICE_COL, ID_COL]
            + list(covars) + list(adjusters) + list(scov))
    sub = df[[c for c in need if c in df.columns]].dropna().copy()
    if sub.empty or sub[ID_COL].nunique() < 100 or len(sub) < 200:
        return None
    sub["age_bar"] = sub.groupby(ID_COL)[AGE_COL].transform("mean")
    sub["age_dev"] = sub[AGE_COL] - sub["age_bar"]
    z = baseline_z(sub, outcome)
    if z is None:
        return None
    sub["_z"] = z
    dev_term = "" if use_device is False else device_term(sub, outcome)
    cov_term = " + ".join(covars)
    adj_term = (" + " + " + ".join(adjusters)) if adjusters else ""
    scov_term = (" + " + " + ".join(scov)) if scov else ""
    formula = (f"_z ~ age_dev + age_bar + {cov_term} "
               f"{dev_term}{adj_term}{scov_term}").strip()
    res, mtype, conv = fit_within_between(formula, sub)
    if res is None:
        return None
    ci = res.conf_int()
    n_long = int((sub.groupby(ID_COL).size() >= 2).sum())
    return {"within_slope": res.params["age_dev"],
            "ci_lo": ci.loc["age_dev", 0], "ci_hi": ci.loc["age_dev", 1],
            "p": res.pvalues["age_dev"], "model": mtype, "converged": bool(conv),
            "n_obs": len(sub), "n_subj": sub[ID_COL].nunique(), "n_long": n_long}


def blup_slopes(df, outcome, covars=COVARS):
    """Person-specific within-person slopes (fixed age_dev + random age_dev BLUP) from
    the random-slope model of fit_aging, specified identically. Returns (fixed, Series
    indexed by participant), or (fixed, None) when the model falls back to a random
    intercept, and (nan, None) when no model fits."""
    covars = [c for c in covars if c in df.columns]
    scov = sensor_covars(df, outcome)
    need = [outcome, AGE_COL, DEVICE_COL, ID_COL] + list(covars) + list(scov)
    sub = df[[c for c in need if c in df.columns]].dropna().copy()
    sub["age_bar"] = sub.groupby(ID_COL)[AGE_COL].transform("mean")
    sub["age_dev"] = sub[AGE_COL] - sub["age_bar"]
    sub["_z"] = baseline_z(sub, outcome)
    scov_term = (" + " + " + ".join(scov)) if scov else ""
    formula = (f"_z ~ age_dev + age_bar + {' + '.join(covars)} "
               f"{device_term(sub, outcome)}{scov_term}").strip()
    res, mtype, _ = fit_within_between(formula, sub)
    if res is None:
        return float("nan"), None
    fixed = res.params["age_dev"]
    if mtype != "mixedlm_rs":
        return fixed, None
    re = pd.DataFrame(res.random_effects).T
    return fixed, fixed + re["age_dev"]


def add_within_between(df, src, prefix):
    """Add `<prefix>_z` (baseline-SD ruler) and its person-mean (`_bar`) and
    deviation (`_dev`) parts, for use as adjusters."""
    z = baseline_z(df, src)
    if z is None:
        z = df[src] - df[src].mean()
    df[f"{prefix}_z"] = z
    df[f"{prefix}_bar"] = df.groupby(ID_COL)[f"{prefix}_z"].transform("mean")
    df[f"{prefix}_dev"] = df[f"{prefix}_z"] - df[f"{prefix}_bar"]
    return df
