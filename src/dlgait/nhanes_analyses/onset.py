"""Age at which each NHANES block starts to decline: broken-stick regression.

Cross-sectional and between-person (one recording per participant): the breakpoint is
the age at which the population mean score bends. Fits are on ages 20-79 (NHANES
top-codes age at 80), adjusted for sex, education and wear days inside the design,
weighted to the survey design, with breakpoint intervals from a bootstrap that resamples
sampling clusters within strata.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess

from dlgait.cohorts.nhanes import (COVARS, cluster_bootstrap_index, load_design,
                                   reweight_accel)
from dlgait.columns import AGE_COL, ID_COL

MAX_AGE = 79
# Every block with a reported onset, in table order; one rng is consumed in this order.
# The reported measures (five facets, physical activity, DLGI) alone define the common
# frame.
ANALYSIS_KEYS = ["L1", "L2", "L3", "L4", "L5", "PA", "MI"]
# The pairwise and sex-stratified tests use this order (21 pairs).
FAMILY_KEYS = ["L1", "L2", "L3", "L4", "L5", "MI", "PA"]
# An onset is drawn only when its bootstrap CI spans <= half the observed age range and
# the post-onset slope excludes zero.
BP_CI_MAX_FRAC = 0.50
# Pre-specified contrasts (earliest vs latest gait facet), listed first in the output.
PRIMARY = {("L5", "L2"), ("L5", "L4")}
SEX_CODE = {"men": 1.0, "women": 0.0}
MIN_STRATUM_N = 100
MIN_BOOT_FRAC = 0.50


# --- the segmented model --------------------------------------------------------------
def _design(age, c, Z):
    cols = [age, np.maximum(0.0, age - c)]
    X = np.column_stack(cols + ([Z] if Z is not None else []))
    return sm.add_constant(X, has_constant="add")


def fit_segment(age, y, c, Z=None, w=None):
    """OLS (WLS with survey weights) of y on [1, age, hinge at c, Z]; (result, SSE)."""
    try:
        X = _design(age, c, Z)
        r = sm.OLS(y, X).fit() if w is None else sm.WLS(y, X, weights=w).fit()
    except Exception:
        return None, np.inf
    resid = np.asarray(r.resid, dtype=float)
    sse = float(np.sum(resid ** 2) if w is None
                else np.sum(np.asarray(w, dtype=float) * resid ** 2))
    if not (np.isfinite(r.aic) and np.isfinite(sse)):
        return None, np.inf
    return r, sse


def brokenstick(age, y, grid, Z=None, w=None):
    """Grid-search the breakpoint minimizing the (weighted) SSE, with >= 30 participants
    on each side. Returns breakpoint, slopes before/after with 95% CIs (conditional on
    the breakpoint), and AIC against a straight line (+2 for the selected breakpoint)."""
    best_c, best_sse, best_r = None, np.inf, None
    for c in grid:
        if (age < c).sum() < 30 or (age > c).sum() < 30:
            continue
        r, sse = fit_segment(age, y, c, Z, w)
        if r is not None and sse < best_sse:
            best_c, best_sse, best_r = c, sse, r
    if best_r is None:
        return None
    b1, b2 = best_r.params[1], best_r.params[2]
    V = np.asarray(best_r.cov_params())
    se_after = float(np.sqrt(max(V[1, 1] + V[2, 2] + 2.0 * V[1, 2], 0.0)))
    se_before = float(np.sqrt(max(V[1, 1], 0.0)))
    lin_X = sm.add_constant(np.column_stack([age] + ([Z] if Z is not None else [])),
                            has_constant="add")
    lin = sm.OLS(y, lin_X).fit() if w is None else sm.WLS(y, lin_X, weights=w).fit()
    aic_seg = float(best_r.aic) + 2.0
    return {
        "breakpoint": float(best_c),
        "slope_before": float(b1),
        "slope_after": float(b1 + b2),
        "slope_after_lo": float(b1 + b2 - 1.96 * se_after),
        "slope_after_hi": float(b1 + b2 + 1.96 * se_after),
        "slope_before_lo": float(b1 - 1.96 * se_before),
        "slope_before_hi": float(b1 + 1.96 * se_before),
        "slope_change": float(b2),
        "p_slope_change": float(best_r.pvalues[2]),
        "aic_segmented": aic_seg,
        "aic_linear": float(lin.aic),
        "delta_aic": float(lin.aic - aic_seg),
        "slope_linear": float(lin.params[1]),
        "n": int(len(age)),
    }


def bootstrap_bp(age, y, grid, n_boot, rng, Z=None, w=None, strata=None, psu=None):
    """Percentile CI of the breakpoint, refitting the full model per replicate; the
    resampling unit is the PSU within stratum when the design is given.
    Returns (lo, hi, n_fitted)."""
    bps = []
    n = len(age)
    clustered = strata is not None and psu is not None
    for _ in range(n_boot):
        idx = (cluster_bootstrap_index(strata, psu, rng) if clustered
               else rng.integers(0, n, n))
        fit = brokenstick(age[idx], y[idx], grid, None if Z is None else Z[idx],
                          None if w is None else w[idx])
        if fit:
            bps.append(fit["breakpoint"])
    if not bps:
        return np.nan, np.nan, 0
    lo, hi = np.percentile(bps, [2.5, 97.5])
    return float(lo), float(hi), len(bps)


def viz_adjust(y, Z):
    """Covariate-adjusted outcome for plotting only: y minus the fitted covariate
    effect, mean added back."""
    if Z is None:
        return y
    try:
        r = sm.OLS(y, sm.add_constant(Z, has_constant="add")).fit()
        return r.resid + y.mean()
    except Exception:
        return y


def deriv_negative_age(age, y, frac=0.5):
    """First age at which the LOWESS curve starts decreasing (NaN if never)."""
    xy = lowess(y, age, frac=frac, return_sorted=True)
    neg = np.where(np.diff(xy[:, 1]) < 0)[0]
    return float(xy[neg[0], 0]) if len(neg) else np.nan


def onset_identified(fit, age):
    span = float(np.nanmax(age) - np.nanmin(age))
    frac = (float(fit["bp_ci_hi"] - fit["bp_ci_lo"]) / span) if span > 0 else np.nan
    lo, hi = fit.get("slope_after_lo"), fit.get("slope_after_hi")
    nonzero = bool(lo is not None and hi is not None and (lo > 0 or hi < 0))
    return {"bp_ci_frac": frac, "slope_after_nonzero": nonzero,
            "onset_identified": bool(frac == frac and frac <= BP_CI_MAX_FRAC and nonzero)}


def _grid(age):
    lo, hi = np.percentile(age, [5, 95])
    return np.arange(np.ceil(lo), np.floor(hi) + 1, 1.0)


def _zmat(sub):
    zc = [c for c in COVARS if c in sub.columns and sub[c].nunique() > 1]
    return sub[zc].to_numpy(float) if zc else None


# --- Fig. 4, Supplementary Fig. 6 and Extended Data Table 3 -------------------------
def decline_onsets(scores, paths=None, n_boot=1000, seed=0, max_age=MAX_AGE,
                   keys=ANALYSIS_KEYS, min_age=None):
    """Broken-stick fit and cluster-bootstrap CI per block on one common complete-case
    sample of ages 20-max_age. Survey weights are re-weighted to the full 20+ analytic
    cohort. One Generator is consumed across `keys` in order, so each block's CI
    depends on the blocks before it. Returns (table, fits) where fits[key] =
    (age, covariate-adjusted y, fit) for the figure.

    min_age (sensitivity) drops younger participants from the fits only: the scores and
    the survey weights stay those of the full 20+ cohort."""
    rng = np.random.default_rng(seed)
    design = reweight_accel(load_design(paths), scores[ID_COL].astype("int64"), paths)
    df_fit = scores[scores[AGE_COL] <= max_age].copy()
    if min_age is not None:
        df_fit = df_fit[df_fit[AGE_COL] >= min_age].copy()
    present = [k for k in keys if k in df_fit.columns]
    df_fit = df_fit[df_fit[present].notna().all(axis=1)].copy()
    rows, fits = [], {}
    for key in present:
        cols = [key, AGE_COL, *COVARS]
        sub = df_fit[[ID_COL] + cols].replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
        zcols = [c for c in COVARS if sub[c].nunique() > 1]
        Z = sub[zcols].to_numpy(float) if zcols else None
        d = design.reindex(sub[ID_COL].astype("int64").values)
        ok = d["w"].notna().to_numpy()
        if not ok.all():
            sub, Z, d = sub[ok], (Z[ok] if Z is not None else None), d[ok]
        w = d["w"].to_numpy(float)
        strata, psu = d["strata"].to_numpy(), d["psu"].to_numpy()
        age, y = sub[AGE_COL].to_numpy(float), sub[key].to_numpy(float)
        grid = _grid(age)
        fit = brokenstick(age, y, grid, Z, w)
        ci_lo, ci_hi, n_ok = bootstrap_bp(age, y, grid, n_boot, rng, Z, w, strata, psu)
        y_adj = viz_adjust(y, Z)
        fit.update({"level": key, "bp_ci_lo": ci_lo, "bp_ci_hi": ci_hi,
                    "n_boot_ok": n_ok, "survey_weighted": True,
                    "lowess_decline_age": deriv_negative_age(age, y_adj)})
        fit.update(onset_identified(fit, age))
        rows.append(fit)
        fits[key] = (age, y_adj, fit)
        print(f"  {key:5s} onset {fit['breakpoint']:.0f} [{ci_lo:.0f}-{ci_hi:.0f}]  "
              f"dAIC={fit['delta_aic']:.1f}")
    return pd.DataFrame(rows), fits


# --- Supplementary Table 10: pairwise onset differences -------------------------------
def common_frame(scores, keys=FAMILY_KEYS, max_age=MAX_AGE):
    cols = [k for k in keys if k in scores.columns] + [AGE_COL] + COVARS
    sub = scores[[ID_COL] + cols].replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
    sub = sub[sub[AGE_COL] <= max_age].reset_index(drop=True)
    return sub, [k for k in keys if k in scores.columns]


def frame_design(sub, paths=None):
    """(w, strata, psu) aligned to `sub`, weights re-weighted to `sub` itself."""
    adj = reweight_accel(load_design(paths), sub[ID_COL].astype("int64"), paths)
    d = adj.reindex(sub[ID_COL].astype("int64").to_numpy())
    if d["w"].notna().mean() < 0.9:
        raise RuntimeError("survey design covers < 90% of the frame")
    return d["w"].to_numpy(float), d["strata"].to_numpy(), d["psu"].to_numpy()


def _two_sided_p(d):
    """Bootstrap two-sided p with an atom at zero (grid-argmin ties)."""
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan
    p_lt, p_gt, p_eq = (d < 0).mean(), (d > 0).mean(), (d == 0).mean()
    return float(min(1.0, 2.0 * min(p_lt, p_gt) + p_eq))


def holm(pvals):
    p = np.asarray(pvals, float)
    out = np.full(p.shape, np.nan)
    idx = np.where(np.isfinite(p))[0]
    idx = idx[np.argsort(p[idx])]
    m, run = len(idx), 0.0
    for i, j in enumerate(idx):
        run = max(run, (m - i) * p[j])
        out[j] = min(1.0, run)
    return out


def breakpoint_differences(scores, paths=None, n_boot=2000, seed=0, max_age=MAX_AGE):
    """Paired cluster bootstrap of every pairwise onset difference among the ten blocks
    on the common frame: one resample per replicate, every block refit on it. Holm over
    the 45 pairs. Returns the pairwise table sorted by p."""
    sub, keys = common_frame(scores, FAMILY_KEYS, max_age)
    age = sub[AGE_COL].to_numpy(float)
    Z = _zmat(sub)
    grid = _grid(age)
    w, strata, psu = frame_design(sub, paths)
    point = {}
    for k in keys:
        f = brokenstick(age, sub[k].to_numpy(float), grid, Z, w)
        point[k] = f["breakpoint"] if f else np.nan
    rng = np.random.default_rng(seed)
    Y = {k: sub[k].to_numpy(float) for k in keys}
    bp = np.full((n_boot, len(keys)), np.nan)
    for b in range(n_boot):
        idx = cluster_bootstrap_index(strata, psu, rng)
        zb, wb, ab = Z[idx], w[idx], age[idx]
        for j, k in enumerate(keys):
            f = brokenstick(ab, Y[k][idx], grid, zb, wb)
            if f:
                bp[b, j] = f["breakpoint"]
    rows = []
    for i, j in itertools.combinations(range(len(keys)), 2):
        d = bp[:, i] - bp[:, j]
        d = d[~np.isnan(d)]
        n_ok = len(d)
        if not n_ok:
            continue
        n_lt, n_eq, n_gt = int((d < 0).sum()), int((d == 0).sum()), int((d > 0).sum())
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"level_i": keys[i], "level_j": keys[j],
                     "bp_i": point[keys[i]], "bp_j": point[keys[j]],
                     "diff_point": point[keys[i]] - point[keys[j]],
                     "diff_boot_median": float(np.median(d)),
                     "ci_lo": float(lo), "ci_hi": float(hi),
                     "p": float(min(1.0, 2.0 * min(n_lt, n_gt) / n_ok + n_eq / n_ok)),
                     "n_lt0": n_lt, "n_eq0": n_eq, "n_gt0": n_gt, "n_boot_ok": n_ok,
                     "primary": (keys[i], keys[j]) in PRIMARY
                                or (keys[j], keys[i]) in PRIMARY})
    res = pd.DataFrame(rows)
    res["p_holm_all"] = holm(res["p"].to_numpy())
    return res.sort_values(["primary", "p"], ascending=[False, True]).reset_index(drop=True)


# --- Extended Data Table 3, last three columns: onset by sex --------------------------
def _fit_frame(frame, key, grid, w=None):
    cols = [key, AGE_COL] + [c for c in COVARS if c in frame.columns]
    d = frame[cols].replace([np.inf, -np.inf], np.nan)
    ok = d.notna().all(axis=1).to_numpy()
    if ok.sum() < MIN_STRATUM_N:
        return None
    d = d.loc[ok]
    return brokenstick(d[AGE_COL].to_numpy(float), d[key].to_numpy(float), grid,
                       _zmat(d), None if w is None else np.asarray(w)[ok])


def breakpoint_by_sex(scores, paths=None, n_boot=2000, seed=0, max_age=MAX_AGE):
    """Onset fitted separately in men and women on the common frame, one breakpoint
    grid from the pooled ages, each stratum adjusted for education and wear days. One
    cluster resample per replicate on the full frame, split by sex, so men - women is
    paired by cluster. Holm across the ten blocks."""
    sub, keys = common_frame(scores, FAMILY_KEYS, max_age)
    age = sub[AGE_COL].to_numpy(float)
    span = float(age.max() - age.min())
    grid = _grid(age)
    frames = {s: sub[sub["msex"] == c].reset_index(drop=True) for s, c in SEX_CODE.items()}
    w, strata, psu = frame_design(sub, paths)
    weights = {s: w[(sub["msex"] == c).to_numpy()] for s, c in SEX_CODE.items()}
    point = {k: {s: _fit_frame(frames[s], k, grid, weights[s]) for s in SEX_CODE}
             for k in keys}

    rng = np.random.default_rng(seed)
    msex = sub["msex"].to_numpy(float)
    boots = {k: {s: [] for s in SEX_CODE} for k in keys}
    diffs = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = cluster_bootstrap_index(strata, psu, rng)
        rep = sub.iloc[idx].reset_index(drop=True)
        wb, rep_sex = w[idx], msex[idx]
        for key in keys:
            got = {}
            for s, code in SEX_CODE.items():
                m = rep_sex == code
                if m.sum() < MIN_STRATUM_N:
                    got[s] = None
                    continue
                fit = _fit_frame(rep.loc[m].reset_index(drop=True), key, grid, wb[m])
                got[s] = None if fit is None else float(fit["breakpoint"])
                if got[s] is not None:
                    boots[key][s].append(got[s])
            if got["men"] is not None and got["women"] is not None:
                diffs[key].append(got["men"] - got["women"])

    min_ok = int(np.ceil(MIN_BOOT_FRAC * n_boot))
    rows = []
    for key in keys:
        r = {"measure": key}
        for s in SEX_CODE:
            fit, bp = point[key][s], np.asarray(boots[key][s], float)
            lo, hi = np.percentile(bp, [2.5, 97.5])
            frac = (float(hi - lo) / span) if span > 0 else np.nan
            nonzero = bool(fit["slope_after_lo"] > 0 or fit["slope_after_hi"] < 0)
            r.update({f"bp_{s}": fit["breakpoint"], f"bp_{s}_lo": lo, f"bp_{s}_hi": hi,
                      f"n_{s}": fit["n"], f"slope_before_{s}": fit["slope_before"],
                      f"slope_after_{s}": fit["slope_after"],
                      f"delta_aic_{s}": fit["delta_aic"], f"bp_ci_frac_{s}": frac,
                      f"slope_after_nonzero_{s}": nonzero,
                      f"onset_identified_{s}": bool(frac == frac
                                                    and frac <= BP_CI_MAX_FRAC and nonzero)})
        d = np.asarray(diffs[key], float)
        d = d[np.isfinite(d)]
        r["diff_point"] = r["bp_men"] - r["bp_women"]
        r["n_boot_ok"] = int(d.size)
        r["inference_ok"] = bool(d.size >= min_ok)
        r["diff_ci_lo"], r["diff_ci_hi"] = np.percentile(d, [2.5, 97.5])
        r["diff_boot_median"] = float(np.median(d))
        r["p"] = _two_sided_p(d)
        r["point_in_ci"] = bool(r["diff_ci_lo"] <= r["diff_point"] <= r["diff_ci_hi"])
        rows.append(r)
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].to_numpy())
    return out


def lifespan_scores(paths=None):
    """The ten block scores on the NHANES 20+ analytic cohort (N = 8,075)."""
    from dlgait.cohorts.nhanes import block_scores, load_nhanes, map_facet_loadings
    nh = load_nhanes(paths, min_age=20)
    return block_scores(nh, map_facet_loadings(paths))


def onset_points(scores, paths=None, max_age=MAX_AGE, keys=ANALYSIS_KEYS):
    """{key: (age, covariate-adjusted score)} on the decline_onsets sample, for the
    figure (no bootstrap)."""
    design = reweight_accel(load_design(paths), scores[ID_COL].astype("int64"), paths)
    df_fit = scores[scores[AGE_COL] <= max_age]
    present = [k for k in keys if k in df_fit.columns]
    df_fit = df_fit[df_fit[present].notna().all(axis=1)]
    out = {}
    for key in present:
        cols = [key, AGE_COL, *COVARS]
        sub = df_fit[[ID_COL] + cols].replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
        sub = sub[design.reindex(sub[ID_COL].astype("int64").values)["w"].notna().to_numpy()]
        out[key] = (sub[AGE_COL].to_numpy(float),
                    viz_adjust(sub[key].to_numpy(float), _zmat(sub)))
    return out
