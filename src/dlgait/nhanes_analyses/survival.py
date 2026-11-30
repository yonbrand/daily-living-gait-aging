"""All-cause mortality in NHANES participants aged 50 and over (Table 3, Supplementary
Table 11).

Per block: Cox hazard ratio per 1 SD, adjusted for age, sex, education, wear days,
accelerometry season (May-October) and an age-80 top-code indicator, fit with the
survey weights and a cluster-robust SE on the sampling PSUs. Discrimination (unweighted):
repeated 5-fold cross-validated Harrell c of age+sex+education with and without the
block, with a 1,000-resample subject bootstrap (predictions held fixed) for its CI.
Every block is fit on the participants carrying all ten scores.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import concordance_index_censored
from sksurv.util import Surv

from dlgait.cohorts.nhanes import (block_scores, load_design, load_nhanes,
                                   map_facet_loadings, reweight_accel)
from dlgait.columns import AGE_COL, ID_COL, WEAR_COL

MIN_AGE = 50
REPEATS = 20
TOPCODE_AGE = 80               # RIDAGEYR 80 means "80 or older"
BASE = [AGE_COL, "msex", "educ", WEAR_COL]
DEMOG = [AGE_COL, "msex", "educ"]   # what exists without a recording
JOINT_KEYS = ["L1", "L2", "L3", "L4", "L5"]
DOMAINS = ["PA"]
MEASURES = ["L1", "L2", "L3", "L4", "L5", "MI", *DOMAINS]


def mortality_frame(paths=None, min_age=MIN_AGE):
    """Block scores (fit on the 20+ cohort) + linked mortality + season, restricted to
    age >= min_age, follow-up > 0 and complete on every reported measure (five facets,
    DLGI, physical activity)."""
    from dlgait.config import load_paths
    paths = paths or load_paths()
    nh = load_nhanes(paths, min_age=20)
    scores = block_scores(nh, map_facet_loadings(paths))
    mort = pd.read_csv(paths.nhanes.mortality).rename(columns={"seqn": ID_COL})
    d = scores.merge(mort[[ID_COL, "event", "time_years"]], on=ID_COL, how="inner")
    lab = pd.read_csv(paths.nhanes.labels).rename(columns={"seqn": ID_COL})
    d = d.merge(lab[[ID_COL, "season_summer"]], on=ID_COL, how="left")
    d = d[(d["time_years"] > 0) & (d[AGE_COL] >= min_age)].copy()
    blocks = [c for c in [*JOINT_KEYS, "MI", *DOMAINS] if c in d.columns]
    d = d[d[blocks].notna().all(axis=1)].reset_index(drop=True)
    d["age_topcode"] = (d[AGE_COL] >= TOPCODE_AGE).astype(int)
    return d


def oof_risk(X, y, repeats, n_splits=5):
    """Out-of-fold Cox risk score, averaged over `repeats` KFold shufflings (seed rep)."""
    acc = np.zeros(len(X))
    for rep in range(repeats):
        for tr, te in KFold(n_splits=n_splits, shuffle=True, random_state=rep).split(X):
            est = make_pipeline(StandardScaler(), CoxPHSurvivalAnalysis(alpha=1e-2))
            est.fit(X[tr], y[tr])
            acc[te] += est.predict(X[te])
    return acc / repeats


def cindex(event, time, risk):
    return concordance_index_censored(event, time, risk)[0]


def boot_p(draws, point):
    """Two-sided null-centred bootstrap p, floored at 1/(B+1)."""
    if not np.isfinite(point):
        return np.nan
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 20:
        return np.nan
    return max(float(np.mean(np.abs(d - point) >= abs(point))), 1.0 / (len(d) + 1))


def ph_p(ldf, term="z"):
    """Schoenfeld proportional-hazards p (unweighted refit, rank time transform)."""
    try:
        from lifelines.statistics import proportional_hazard_test
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = CoxPHFitter().fit(ldf, "time", "event")
            ph = proportional_hazard_test(f, ldf, time_transform="rank")
        return float(ph.summary.loc[term, "p"])
    except Exception:
        return np.nan


def _boot_dc(ev, ti, pairs, n=1000):
    """Subject bootstrap (default_rng(0)) of c-index differences with predictions fixed.
    `pairs` is a list of (full, base) risk arrays (base None = crude c)."""
    rng = np.random.default_rng(0)
    out = [[] for _ in pairs]
    nn = len(ev)
    for _ in range(n):
        idx = rng.integers(0, nn, nn)
        e, t = ev[idx], ti[idx]
        if e.sum() < 5:
            continue
        try:
            vals = [cindex(e, t, f[idx]) - (cindex(e, t, b[idx]) if b is not None else 0.0)
                    for f, b in pairs]
        except (ValueError, ZeroDivisionError):
            continue
        for lst, v in zip(out, vals):
            if np.isfinite(v):
                lst.append(v)
    return out


def _pct(d):
    return np.percentile(d, [2.5, 97.5]) if len(d) >= 20 else (np.nan, np.nan)


def analyze_metric(d, col, label, repeats, covars, demog=DEMOG, design=None):
    """HR per 1 SD (survey-weighted, cluster-robust), Schoenfeld p, and the
    cross-validated c-index increment over `demog` (and inside `covars`)."""
    keep = list(dict.fromkeys([*covars, *demog]))
    sub = d[[col, "event", "time_years", *keep]].replace([np.inf, -np.inf], np.nan).dropna()
    sd = sub[col].std(ddof=1)
    z = (sub[col] - sub[col].mean()) / sd
    ldf = pd.DataFrame({"z": z.to_numpy()})
    dropped = []
    for c in covars:                       # a covariate constant on these rows is singular
        v = sub[c].to_numpy()
        if np.nanstd(v) < 1e-12:
            dropped.append(c)
            continue
        ldf[c] = v
    covars_fit = [c for c in covars if c not in dropped]
    ldf["time"] = sub["time_years"].to_numpy()
    ldf["event"] = sub["event"].to_numpy()
    fit_kw, weighted = {}, False
    if design is not None:
        dz = design.reindex(sub.index)
        if dz["w"].notna().mean() > 0.9:
            ldf["_w"] = dz["w"].to_numpy(float)
            ldf["_psu"] = pd.factorize(dz["psu"].to_numpy())[0]
            fit_kw = {"weights_col": "_w", "cluster_col": "_psu", "robust": True}
            weighted = True
    cph = CoxPHFitter().fit(ldf, "time", "event", **fit_kw)
    coef = float(cph.params_["z"])
    lo, hi = cph.confidence_intervals_.loc["z"].to_numpy()
    p = float(cph.summary.loc["z", "p"])
    php = ph_p(ldf[["z", *covars_fit, "time", "event"]])

    y = Surv.from_arrays(sub["event"].astype(bool).to_numpy(), sub["time_years"].to_numpy())
    ev, ti = y["event"], y["time"]
    zz = z.to_numpy()
    Xdem = sub[demog].to_numpy(float)
    oof_b = oof_risk(Xdem, y, repeats)
    oof_f = oof_risk(np.column_stack([Xdem, zz]), y, repeats)
    oof_c = oof_risk(zz.reshape(-1, 1), y, repeats)
    c_base, c_full, c_crude = (cindex(ev, ti, r) for r in (oof_b, oof_f, oof_c))
    if list(covars_fit) == list(demog):
        oof_ab, oof_af = oof_b, oof_f
    else:
        Xadj = sub[covars_fit].to_numpy(float)
        oof_ab = oof_risk(Xadj, y, repeats)
        oof_af = oof_risk(np.column_stack([Xadj, zz]), y, repeats)
    c_adj_base, c_adj_full = cindex(ev, ti, oof_ab), cindex(ev, ti, oof_af)
    dcs, ccs, dms = _boot_dc(ev, ti, [(oof_f, oof_b), (oof_c, None), (oof_af, oof_ab)])
    delta_c, delta_c_meas = float(c_full - c_base), float(c_adj_full - c_adj_base)
    dc_lo, dc_hi = _pct(dcs)
    cc_lo, cc_hi = _pct(ccs)
    dm_lo, dm_hi = _pct(dms)
    return {"metric": col, "label": label, "n": int(len(sub)),
            "deaths": int(sub["event"].sum()),
            "hr_per_sd": float(np.exp(coef)), "hr_lo": float(np.exp(lo)),
            "hr_hi": float(np.exp(hi)), "hr_p": p, "ph_p": php, "abs_loghr": abs(coef),
            "c_base": float(c_base), "c_full": float(c_full), "delta_c": delta_c,
            "dc_lo": float(dc_lo), "dc_hi": float(dc_hi), "dc_p": boot_p(dcs, delta_c),
            "dc_ndraw": int(len(dcs)),
            "c_adj_base": float(c_adj_base), "c_adj_full": float(c_adj_full),
            "delta_c_meas": delta_c_meas, "dcm_lo": float(dm_lo), "dcm_hi": float(dm_hi),
            "dcm_p": boot_p(dms, delta_c_meas),
            "c_crude": float(c_crude), "cc_lo": float(cc_lo), "cc_hi": float(cc_hi),
            "survey_weighted": bool(weighted)}


def analyze_joint(d, repeats, keys, covars, demog=DEMOG):
    """Cross-validated c-index increment of several blocks entered together."""
    cols = [k for k in keys if k in d.columns]
    keep = list(dict.fromkeys([*covars, *demog]))
    sub = d[[*cols, "event", "time_years", *keep]].replace([np.inf, -np.inf], np.nan).dropna()
    Z = np.column_stack([((sub[c] - sub[c].mean()) / sub[c].std(ddof=1)).to_numpy()
                         for c in cols])
    y = Surv.from_arrays(sub["event"].astype(bool).to_numpy(), sub["time_years"].to_numpy())
    ev, ti = y["event"], y["time"]
    Xdem = sub[demog].to_numpy(float)
    oof_b = oof_risk(Xdem, y, repeats)
    oof_f = oof_risk(np.column_stack([Xdem, Z]), y, repeats)
    Xadj = sub[covars].to_numpy(float)
    oof_ab = oof_risk(Xadj, y, repeats)
    oof_af = oof_risk(np.column_stack([Xadj, Z]), y, repeats)
    c_base, c_full = cindex(ev, ti, oof_b), cindex(ev, ti, oof_f)
    c_adj_base, c_adj_full = cindex(ev, ti, oof_ab), cindex(ev, ti, oof_af)
    dcs, dms = _boot_dc(ev, ti, [(oof_f, oof_b), (oof_af, oof_ab)])
    delta_c, delta_c_meas = float(c_full - c_base), float(c_adj_full - c_adj_base)
    dc_lo, dc_hi = _pct(dcs)
    dm_lo, dm_hi = _pct(dms)
    return {"n": int(len(sub)), "deaths": int(sub["event"].sum()),
            "hr_per_sd": np.nan, "hr_lo": np.nan, "hr_hi": np.nan, "hr_p": np.nan,
            "abs_loghr": np.nan, "c_base": float(c_base), "c_full": float(c_full),
            "delta_c": delta_c, "dc_lo": float(dc_lo), "dc_hi": float(dc_hi),
            "dc_p": boot_p(dcs, delta_c), "dc_ndraw": int(len(dcs)),
            "c_adj_base": float(c_adj_base), "c_adj_full": float(c_adj_full),
            "delta_c_meas": delta_c_meas, "dcm_lo": float(dm_lo), "dcm_hi": float(dm_hi),
            "dcm_p": boot_p(dms, delta_c_meas),
            "c_crude": np.nan, "cc_lo": np.nan, "cc_hi": np.nan}


def mortality_table(paths=None, repeats=REPEATS):
    """One row per block (ranked by |log HR|) plus the two joint rows."""
    from dlgait.config import load_paths
    paths = paths or load_paths()
    d = mortality_frame(paths)
    covars = [*BASE, "season_summer", "age_topcode"]
    adj = reweight_accel(load_design(paths), d[ID_COL].astype("int64"), paths)
    design = adj.reindex(d[ID_COL].astype("int64").to_numpy()).set_index(d.index)
    rows = [analyze_metric(d, k, k, repeats, covars, DEMOG, design) for k in MEASURES]
    tbl = pd.DataFrame(rows).sort_values("abs_loghr", ascending=False).reset_index(drop=True)
    tbl.insert(0, "rank", np.arange(1, len(tbl) + 1))
    joints = [{**analyze_joint(d, repeats, JOINT_KEYS, covars), "metric": "ALL",
               "label": "All facets (joint)"},
              {**analyze_joint(d, repeats, [*JOINT_KEYS, *DOMAINS], covars),
               "metric": "ALLDOM", "label": "All facets + physical activity (joint)"}]
    out = pd.concat([tbl, pd.DataFrame([{**j, "rank": len(tbl) + 1 + i}
                                        for i, j in enumerate(joints)])],
                    ignore_index=True)
    out["mean_age"] = float(d[AGE_COL].mean())
    out["mean_fu_years"] = float(d["time_years"].mean())
    return out


def bh(p):
    """Benjamini-Hochberg q values."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    q = np.empty(m)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1]
    return np.minimum(q, 1.0)
