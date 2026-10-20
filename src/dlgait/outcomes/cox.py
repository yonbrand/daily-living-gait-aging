"""Cox fits, cross-validated Harrell's c and the bootstrap increment in c.

Frames carry duration `_time` and event `_event`. Cross-validated c pools the
out-of-fold partial hazards of a 5-fold split (np.random.RandomState(0) permutation of
the sample's row order) into one concordance. The increment in c between two models is
tested by 1000 participant bootstrap resamples (np.random.default_rng(0)) with the
out-of-fold predictions held fixed: percentile 95% CI and a two-sided null-centred p.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from scipy.stats import chi2

CV_K = 5
CV_SEED = 0
BOOT_B = 1000
BOOT_SEED = 0


def fit_cox(sub):
    """Cox fit on every column of `sub`; None on failure or too few events."""
    if sub["_event"].nunique() < 2 or sub["_event"].sum() < 5 or len(sub) < 20:
        return None
    try:
        cph = CoxPHFitter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cph.fit(sub, duration_col="_time", event_col="_event")
        return cph
    except Exception:
        return None


def cv_oof_risk(sub, predictors, k=CV_K, seed=CV_SEED):
    """Pooled out-of-fold partial hazard (aligned to `sub`'s rows) of a Cox model on
    `predictors`; None if any fold cannot be fit."""
    n = len(sub)
    if n < 2 * k or not predictors:
        return None
    S = sub[["_time", "_event"] + list(predictors)].reset_index(drop=True)
    folds = np.array_split(np.random.RandomState(seed).permutation(n), k)
    risk = np.full(n, np.nan)
    for f in range(k):
        te = folds[f]
        tr = np.concatenate([folds[j] for j in range(k) if j != f])
        train = S.iloc[tr]
        if train["_event"].sum() < 5 or train["_event"].nunique() < 2:
            return None
        try:
            cph = CoxPHFitter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cph.fit(train, duration_col="_time", event_col="_event")
            ph = cph.predict_partial_hazard(S.iloc[te][list(predictors)])
        except Exception:
            return None
        risk[te] = np.asarray(ph, dtype=float).ravel()
    if not np.isfinite(risk).all() or S["_event"].nunique() < 2:
        return None
    return risk


def c_from_risk(sub, risk):
    """Harrell's c of a risk vector aligned to `sub` (nan if risk is None)."""
    if risk is None:
        return np.nan
    return float(concordance_index(sub["_time"].to_numpy(),
                                   -np.asarray(risk, dtype=float),
                                   sub["_event"].to_numpy()))


def boot_delta_c(time, event, risk_full, risk_base, n_boot=BOOT_B, seed=BOOT_SEED):
    """(delta_c, lo, hi, p, n_draws) for c(risk_full) - c(risk_base)."""
    t = np.asarray(time, dtype=float).ravel()
    e = np.asarray(event, dtype=float).ravel()
    if risk_full is None or risk_base is None:
        return np.nan, np.nan, np.nan, np.nan, 0
    rf = np.asarray(risk_full, dtype=float).ravel()
    rb = np.asarray(risk_base, dtype=float).ravel()
    if not (len(t) == len(e) == len(rf) == len(rb)):
        return np.nan, np.nan, np.nan, np.nan, 0
    ok = np.isfinite(t) & np.isfinite(e) & np.isfinite(rf) & np.isfinite(rb)
    t, e, rf, rb = t[ok], e[ok], rf[ok], rb[ok]
    n = len(t)
    if n < 2 * CV_K or e.sum() < 5:
        return np.nan, np.nan, np.nan, np.nan, 0
    try:
        d_hat = concordance_index(t, -rf, e) - concordance_index(t, -rb, e)
    except (ValueError, ZeroDivisionError):
        return np.nan, np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if e[idx].sum() < 5:
            continue
        try:
            dv = (concordance_index(t[idx], -rf[idx], e[idx])
                  - concordance_index(t[idx], -rb[idx], e[idx]))
        except (ValueError, ZeroDivisionError):
            continue
        if np.isfinite(dv):
            draws.append(dv)
    if len(draws) < 20:
        return float(d_hat), np.nan, np.nan, np.nan, len(draws)
    draws = np.asarray(draws, dtype=float)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p = float(np.mean(np.abs(draws - d_hat) >= abs(d_hat)))
    return float(d_hat), float(lo), float(hi), max(p, 1.0 / (len(draws) + 1)), len(draws)


def delta_c_row(sub, demog, measure_cols, adj_cols=()):
    """Cross-validated c with and without `measure_cols`, twice: over `demog` alone
    (delta_c, dc_*) and over demog + `adj_cols` (delta_c_meas, dcm_*; the recording-
    adjusted pair the tables report). Returns (cv_c, cv_cov_c, dict)."""
    demog, measure_cols, adj_cols = list(demog), list(measure_cols), list(adj_cols)
    t, e = sub["_time"].to_numpy(), sub["_event"].to_numpy()
    r_base = cv_oof_risk(sub, demog)
    r_full = cv_oof_risk(sub, demog + measure_cols)
    d, lo, hi, p, nb = boot_delta_c(t, e, r_full, r_base)
    if adj_cols:
        r_abase = cv_oof_risk(sub, demog + adj_cols)
        r_afull = cv_oof_risk(sub, demog + adj_cols + measure_cols)
        dm, mlo, mhi, mp, _ = boot_delta_c(t, e, r_afull, r_abase)
    else:
        r_abase, r_afull = r_base, r_full
        dm, mlo, mhi, mp = d, lo, hi, p
    return (c_from_risk(sub, r_full), c_from_risk(sub, r_base),
            {"delta_c": d, "dc_lo": lo, "dc_hi": hi, "dc_p": p, "dc_ndraw": nb,
             "cv_adj_cov_c_index": c_from_risk(sub, r_abase),
             "cv_adj_c_index": c_from_risk(sub, r_afull),
             "delta_c_meas": dm, "dcm_lo": mlo, "dcm_hi": mhi, "dcm_p": mp})


def ph_p(fitted, sub, term):
    """Schoenfeld (rank time transform) proportional-hazards p for one term."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ph = proportional_hazard_test(fitted, sub, time_transform="rank")
        return float(ph.summary.loc[term, "p"])
    except Exception:
        return np.nan


def _hr(cph, term):
    s = cph.summary.loc[term]
    return {"HR": float(np.exp(s["coef"])), "ci_lo": float(np.exp(s["coef lower 95%"])),
            "ci_hi": float(np.exp(s["coef upper 95%"])), "p": float(s["p"])}


def _lr_p(full, red, df):
    return float(chi2.sf(2 * (full.log_likelihood_ - red.log_likelihood_), df=df))


def fit_predictor(fixed, raw, zcol, demog, adj, standardize=True):
    """One measure on its analysis sample: `raw` standardized on the sample into
    `zcol` (used as is with standardize=False), Cox on demog + adj + zcol. Returns HR, CI, p, the LR p against demog + adj,
    in-sample c, cross-validated c pairs and the Schoenfeld p; None if a fit fails."""
    cov_full = list(demog) + list(adj)
    sub = fixed[["_time", "_event", raw] + cov_full].copy()
    if standardize:
        sd = sub[raw].std()
        sub[zcol] = (sub[raw] - sub[raw].mean()) / (sd if sd and np.isfinite(sd)
                                                     else 1.0)
    else:
        sub[zcol] = sub[raw]
    if zcol != raw:
        sub = sub.drop(columns=[raw])
    full = fit_cox(sub[["_time", "_event"] + cov_full + [zcol]])
    demo = fit_cox(sub[["_time", "_event"] + list(demog)])
    red = fit_cox(sub[["_time", "_event"] + cov_full])
    if full is None or demo is None:
        return None
    lr_p = _lr_p(full, red, 1) if red is not None else np.nan
    cv_c, cv_cov, dc = delta_c_row(sub, demog, [zcol], adj)
    return {**_hr(full, zcol), "lr_p": lr_p, "c_index": float(full.concordance_index_),
            "cov_c_index": float(demo.concordance_index_),
            "cv_c_index": cv_c, "cv_cov_c_index": cv_cov, **dc,
            "ph_p": ph_p(full, sub, zcol), "n": int(len(sub)),
            "events": int(sub["_event"].sum()), "cov_set": "+".join(cov_full)}


def fit_joint(fixed, raws, zcols, demog, adj, standardize=True):
    """Joint Cox with several measures (each standardized on the sample unless
    standardize=False): no single HR;
    LR p against demog + adj and the cross-validated c pairs. None on failure."""
    cov_full = list(demog) + list(adj)
    sub = fixed[["_time", "_event"] + cov_full].copy()
    for raw, z in zip(raws, zcols):
        if not standardize:
            sub[z] = fixed[raw]
            continue
        sd = fixed[raw].std()
        sub[z] = (fixed[raw] - fixed[raw].mean()) / (sd if sd and np.isfinite(sd) else 1.0)
    full = fit_cox(sub[["_time", "_event"] + cov_full + list(zcols)])
    red = fit_cox(sub[["_time", "_event"] + cov_full])
    if full is None:
        return None
    lr_p = _lr_p(full, red, len(zcols)) if red is not None else np.nan
    cv_c, cv_cov, dc = delta_c_row(sub, demog, list(zcols), adj)
    return {"HR": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan, "lr_p": lr_p,
            "c_index": float(full.concordance_index_), "cov_c_index": np.nan,
            "cv_c_index": cv_c, "cv_cov_c_index": cv_cov, **dc, "ph_p": np.nan,
            "n": int(len(sub)), "events": int(sub["_event"].sum()),
            "cov_set": "+".join(cov_full + list(zcols))}


def increment(fixed, anchor_keys, add_keys, demog, adj):
    """Nested contrast: demog + adj + anchor scores versus the same plus `add_keys`
    (scores pc_<key>_raw standardized on the sample). LR test with df = len(add_keys),
    the HR of a single added term, and the cross-validated increment in c."""
    keys = list(dict.fromkeys(list(anchor_keys) + list(add_keys)))
    zdf = {}
    for k in keys:
        r = fixed[f"pc_{k}_raw"]
        sd = r.std()
        zdf[f"pc_{k}_z"] = (r - r.mean()) / (sd if sd and np.isfinite(sd) else 1.0)
    cov_full = list(demog) + list(adj)
    sub = pd.concat([fixed[["_time", "_event"] + cov_full],
                     pd.DataFrame(zdf, index=fixed.index)], axis=1)
    anchor_z = [f"pc_{k}_z" for k in anchor_keys]
    add_z = [f"pc_{k}_z" for k in add_keys]
    full = fit_cox(sub[["_time", "_event"] + cov_full + anchor_z + add_z])
    red = fit_cox(sub[["_time", "_event"] + cov_full + anchor_z])
    if full is None or red is None:
        return None
    hr = (_hr(full, add_z[0]) if len(add_z) == 1
          else {"HR": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p": np.nan})
    cv_c, cv_cov, dc = delta_c_row(sub, list(demog) + anchor_z, add_z, adj)
    return {**hr, "lr_p": _lr_p(full, red, len(add_z)), "lr_df": len(add_z),
            "cv_c_index": cv_c, "cv_cov_c_index": cv_cov, **dc,
            "n": int(len(sub)), "events": int(sub["_event"].sum()),
            "anchor": "+".join(anchor_keys) if anchor_keys else "demographics only",
            "added": "+".join(add_keys)}
