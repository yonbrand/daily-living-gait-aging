"""Super movers (Verghese phenotype) on the wrist.

A super mover is aged 80 or older, free of dementia, and walks at least 1.5 SD faster
on the in-clinic 8-ft walk than expected for their age within their sex (sex-stratified
OLS on age, residual over that sex's residual SD). The qualifying (index) visit is each
participant's first visit meeting all three criteria. Scores keep the full-cohort
first-recording PC1 loadings and SD ruler. Recordings with fewer than MIN_BOUTS walking
bouts are not used (variability and distribution features need several bouts).

Group differences at the qualifying visit and in subsequent annual change come from a
mixed model in years since the qualifying visit (score ~ super * t_study + index age +
covariates, random slope on t_study, falling back to a random intercept). Wrist scores
are adjusted for sex, education, device, recording season and wear days; clinical
measures for sex and education.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from dlgait.columns import AGE_COL, CLINIC_REF, DEVICE_COL, ID_COL
from dlgait.facets import (DLGI_WEIGHTS, GSI_WEIGHTS, attach_domain_scores, baseline_pc1,
                           resolve_facets, weighted_index)
from dlgait.stats.lmm import baseline_z, sensor_covars

AGE_MIN = 80.0
SD_THRESHOLD = 1.5
DEMENTIA_COL = "dementia"
MIN_BOUTS = 10
BOUT_COUNT_COL = "n_bouts"
SCORE_ORDER = ["L1", "L2", "L3", "L4", "L5", "MI", "PA", "SLEEP", "CIRC", "GSI"]
FIG_ORDER = ["L1", "L2", "L3", "L4", "L5", "PA", "SLEEP", "CIRC", "MI", "GSI"]
# (column, sign): clinical measures oriented higher = better before standardizing
CLINICAL_SLOPE = [("cogn_global", +1), ("motor10", +1), ("parksc", -1), ("rosbsum", -1)]
COVARS_CLINICAL = ["index_age", "C(msex)", "educ"]


def build_scores(df):
    """Attach the ten scores on the full-cohort baseline-SD ruler; returns (df, cols)."""
    facets = resolve_facets(df, verbose=False)
    pc = {}
    for k, cols in facets.items():
        df[f"pc_{k}"] = baseline_pc1(df, cols)
        pc[k] = f"pc_{k}"
    df["pc_MI"] = weighted_index(df, pc, DLGI_WEIGHTS)
    pc["MI"] = "pc_MI"
    df, domains = attach_domain_scores(df, verbose=False)
    for k in domains:
        pc[k] = f"pc_{k}"
    df["pc_GSI"] = weighted_index(df, pc, GSI_WEIGHTS)
    pc["GSI"] = "pc_GSI"
    for col in pc.values():
        df[col] = baseline_z(df, col)
    return df, {k: pc[k] for k in SCORE_ORDER}


def bout_qualified(frame):
    n = frame[BOUT_COUNT_COL]
    return (n >= MIN_BOUTS) | n.isna()


def eligible_index(df):
    """Each participant's first visit at age >= 80 with a clinic walk and no dementia."""
    frame = df.sort_values(AGE_COL)
    ok = ((frame[AGE_COL] >= AGE_MIN) & frame[CLINIC_REF].notna()
          & (frame[DEMENTIA_COL] == 0) & bout_qualified(frame))
    return frame[ok].groupby(ID_COL).head(1).copy()


def assign_phenotype(idx):
    idx = idx.copy()
    z = pd.Series(np.nan, index=idx.index, dtype=float)
    for _, g in idx.groupby("msex"):
        d = g[[CLINIC_REF, AGE_COL]].dropna()
        if len(d) < 30:
            continue
        resid = smf.ols(f"{CLINIC_REF} ~ {AGE_COL}", d).fit().resid
        sd = resid.std(ddof=1)
        if np.isfinite(sd) and sd > 0:
            z.loc[d.index] = resid / sd
    idx["z_speed"] = z
    idx["super"] = (z >= SD_THRESHOLD).astype(int)
    return idx


def post_index_visits(df, idx):
    """Visits from the qualifying visit onward, with index_age and t_study."""
    index_age = idx.set_index(ID_COL)[AGE_COL]
    sub = df[df[ID_COL].isin(index_age.index)].copy()
    sub["index_age"] = sub[ID_COL].map(index_age)
    sub = sub[sub[AGE_COL] >= sub["index_age"] - 1e-9].copy()
    sub = sub[bout_qualified(sub)].copy()
    sub["t_study"] = sub[AGE_COL] - sub["index_age"]
    return sub


def fit_mixed(formula, sub, slope_var):
    """Random slope (lbfgs, then powell), then random intercept; the first converged
    fit with a non-degenerate slope variance wins. Returns (fit, label)."""
    candidates = [("random_slope", "lbfgs", {"re_formula": f"~{slope_var}"}),
                  ("random_slope", "powell", {"re_formula": f"~{slope_var}"}),
                  ("random_intercept", "lbfgs", {}),
                  ("random_intercept", "powell", {})]
    first = (None, "")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, method, kw in candidates:
            try:
                f = smf.mixedlm(formula, sub, groups=sub[ID_COL], **kw).fit(method=method)
            except Exception:
                continue
            ok = bool(getattr(f, "converged", True))
            if ok and kw:
                ok = float(np.asarray(f.cov_re)[-1, -1]) > 1e-8
            if ok:
                return f, name if name == "random_slope" else name + "_fallback"
            if first[0] is None:
                first = (f, name + "_unconverged")
    return first


def _wrist_terms(frame):
    terms = ["C(msex)", "educ"]
    if frame[DEVICE_COL].nunique() > 1:
        terms.append("C(device)")
    for c in sensor_covars(frame):
        if c in frame.columns and frame[c].notna().any() and frame[c].nunique() > 1:
            terms.append(c)
    return terms


def marginal_lines(fit, sub, span):
    """Model-implied mean trajectory per group, marginalised over the whole sample."""
    xs = np.array(span)
    out = {}
    for g, name in [(0, "peer"), (1, "super")]:
        ys = []
        for x in xs:
            rep = sub.copy()
            rep["super"] = g
            rep["t_study"] = x
            ys.append(float(np.mean(fit.predict(rep))))
        out[name] = (xs, np.array(ys))
    return out


def compare_slopes(df, idx, score_cols):
    """Difference at the qualifying visit and in annual change for each wrist score, on
    the visits complete on all ten scores. Returns (table, lines, post)."""
    post = post_index_visits(df, idx).merge(idx[[ID_COL, "super"]], on=ID_COL, how="inner")
    t_span = (0.0, float(np.nanpercentile(post["t_study"], 95)))
    cols = [score_cols[k] for k in SCORE_ORDER]
    post = post[post[cols].notna().all(axis=1)].copy()
    rows, lines = [], {}
    for key in SCORE_ORDER:
        col = score_cols[key]
        terms = _wrist_terms(post)
        need = [col, "super", "t_study", ID_COL, "index_age", AGE_COL, "msex", "educ",
                DEVICE_COL, "wear_days"] + [t for t in terms if t in post.columns]
        sub = post[list(dict.fromkeys(need))].dropna()
        fit, mtype = fit_mixed(f"{col} ~ super * t_study + index_age + " + " + ".join(terms),
                               sub, "t_study")
        ci = fit.conf_int()
        inter = "super:t_study"
        rows.append({"key": key, "model": mtype, "n_obs": len(sub),
                     "n_subj": sub[ID_COL].nunique(),
                     "n_long": int((sub.groupby(ID_COL).size() >= 2).sum()),
                     "entry_diff": fit.params["super"], "entry_ci_lo": ci.loc["super", 0],
                     "entry_ci_hi": ci.loc["super", 1], "entry_p": fit.pvalues["super"],
                     "entry_slope_diff": fit.params[inter],
                     "entry_slope_ci_lo": ci.loc[inter, 0],
                     "entry_slope_ci_hi": ci.loc[inter, 1],
                     "entry_slope_p": fit.pvalues[inter]})
        lines[key] = marginal_lines(fit, sub, t_span)
    return pd.DataFrame(rows), lines, post


def compare_clinical_slopes(df, idx):
    """The same decomposition for the clinical measures, oriented higher = better."""
    post = post_index_visits(df, idx).merge(idx[[ID_COL, "super"]], on=ID_COL, how="inner")
    rows = []
    for col, sign in CLINICAL_SLOPE:
        sub = post[[ID_COL, "super", "t_study", "index_age", AGE_COL, "msex", "educ",
                    col]].dropna().copy()
        sub["y"] = baseline_z(sub, col, sign=sign)
        fit, mtype = fit_mixed("y ~ super * t_study + " + " + ".join(COVARS_CLINICAL), sub,
                               "t_study")
        ci = fit.conf_int()
        inter = "super:t_study"
        rows.append({"outcome": col, "sign": sign, "model": mtype, "n_obs": len(sub),
                     "n_subj": sub[ID_COL].nunique(),
                     "n_super": int(sub.loc[sub["super"] == 1, ID_COL].nunique()),
                     "diff": fit.params["super"], "ci_lo": ci.loc["super", 0],
                     "ci_hi": ci.loc["super", 1], "p": fit.pvalues["super"],
                     "slope_diff": fit.params[inter], "slope_lo": ci.loc[inter, 0],
                     "slope_hi": ci.loc[inter, 1], "slope_p": fit.pvalues[inter]})
    return pd.DataFrame(rows)
