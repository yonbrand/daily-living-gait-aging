"""Does summarizing daily-living gait as the DLGI lose prognostic information?

Every model carries age, sex, education and clinic gait speed, and adds:
  A  the DLGI (Cox; identical to the clinical-utility M3 model)
  B  the five facet scores (Cox)
  C  every daily-living gait feature, elastic-net Cox (covariates unpenalized)
  D  every daily-living gait feature, XGBoost survival:cox with a Breslow baseline
Preprocessing (1%/99% clipping, median imputation, z-scoring) and tuning (inner 3-fold
CV on Harrell's c) happen inside the training folds. Five repeats of stratified 5-fold
CV share their seeds with the clinical-utility analysis; CIs come from a participant
bootstrap rerunning the whole nested pipeline.
"""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import CoxPHFitter
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedGroupKFold

from dlgait.clinic import utility as U
from dlgait.columns import AGE_COL, CLINIC_REF, ID_COL
from dlgait.facets import FACETS, resolve_facets

# the 465 daily-living gait feature names of the original allow-list
GAIT_ALL = json.loads((Path(__file__).with_name("gait_all_columns.json")).read_text())
MODELS = "ABCD"
D_METRICS = ["c", "unoc", "brier", "ipa"]
L1_RATIOS = [0.1, 0.5, 0.9]
N_ALPHAS = 50
XGB_GRID = [dict(max_depth=d, n_estimators=n, min_child_weight=w)
            for d in (2, 3) for n in (150, 400) for w in (5, 20)]
XGB_FIXED = dict(learning_rate=0.03, subsample=0.8, colsample_bynode=0.5,
                 objective="survival:cox", tree_method="hist", n_jobs=1, verbosity=0)
SEED = U.SEED
REPEATS = 5
BOOT = 200


def gait_features(df, feat):
    """Add raw_<col> for every daily-living gait feature (allow-list plus facet
    features) to `feat`; returns (feat, ml_cols)."""
    facets = resolve_facets(df, verbose=False)
    facet_cols = {c for k in FACETS for c in facets[k] if c in df.columns}
    ml = sorted(set(GAIT_ALL) | facet_cols)
    ml = [c for c in ml if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    first = df.sort_values(AGE_COL).groupby(ID_COL).head(1).set_index(ID_COL)
    feat = feat[[c for c in feat.columns if not c.startswith("raw_")]]
    feat = feat.join(first[ml].add_prefix("raw_"), how="left")
    return feat, ["raw_" + c for c in ml]


class Prep:
    """1%/99% clipping, median imputation, z-scoring; train-constant columns dropped."""

    def fit(self, x):
        lo, hi = x.quantile(0.01), x.quantile(0.99)
        xc = x.clip(lo, hi, axis=1)
        med = xc.median()
        xc = xc.fillna(med)
        sd = xc.std()
        keep = sd[(sd > 1e-12) & sd.notna()].index
        self.lo, self.hi, self.med = lo[keep], hi[keep], med[keep]
        self.mu, self.sd, self.cols = xc[keep].mean(), sd[keep], list(keep)
        return self

    def transform(self, x):
        xc = x[self.cols].clip(self.lo, self.hi, axis=1).fillna(self.med)
        return ((xc - self.mu) / self.sd).values.astype(float)


def _ml_frame(s, feat, idx, covs, ml_cols):
    """Covariates and clinic walk first (penalty 0 in the elastic net), then features."""
    x = feat.loc[s.index.values[idx], [CLINIC_REF] + ml_cols].reset_index(drop=True)
    return pd.concat([s.iloc[idx][covs].reset_index(drop=True), x], axis=1)


def _y(t, e):
    return np.array(list(zip(e.astype(bool), t)), dtype=[("e", bool), ("t", float)])


def _hc(t, e, risk):
    return concordance_index(t, -risk, e)


def _inner_splits(e, groups, seed):
    skf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(e)), e, groups))


def _coxnet(x, t, e, n_free, l1, alphas=None):
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    pf = np.ones(x.shape[1])
    pf[:n_free] = 0.0
    m = CoxnetSurvivalAnalysis(l1_ratio=l1, n_alphas=N_ALPHAS, alpha_min_ratio=0.01,
                               alphas=alphas, penalty_factor=pf, max_iter=100000,
                               fit_baseline_model=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(x, _y(t, e))
    return m


def fit_predict_coxnet(xtr_df, t, e, groups, xte_df, h, n_free, seed):
    best = (-np.inf, None, None)
    for l1 in L1_RATIOS:
        prep = Prep().fit(xtr_df)
        alphas = _coxnet(prep.transform(xtr_df), t, e, n_free, l1).alphas_
        scores, cnt = np.zeros(len(alphas)), np.zeros(len(alphas))
        for itr, ite in _inner_splits(e, groups, seed):
            p = Prep().fit(xtr_df.iloc[itr])
            try:
                m = _coxnet(p.transform(xtr_df.iloc[itr]), t[itr], e[itr], n_free, l1,
                            alphas=alphas)
            except (ArithmeticError, ValueError):
                continue
            xv = p.transform(xtr_df.iloc[ite])
            for j, a in enumerate(m.alphas_):
                scores[j] += _hc(t[ite], e[ite], m.predict(xv, alpha=a))
                cnt[j] += 1
        mean = np.where(cnt == 3, scores / np.maximum(cnt, 1), -np.inf)
        j = int(np.argmax(mean))
        if mean[j] > best[0]:
            best = (mean[j], l1, alphas[j])
    _, l1, a = best
    prep = Prep().fit(xtr_df)
    m = _coxnet(prep.transform(xtr_df), t, e, n_free, l1, alphas=[a])
    sf = m.predict_survival_function(prep.transform(xte_df), alpha=a)
    risk = np.array([1.0 - f(min(h, f.x[-1])) for f in sf])
    nz = int((np.abs(m.coef_[n_free:, 0]) > 0).sum())
    return risk, dict(l1_ratio=l1, alpha=float(a), n_nonzero_gait=nz)


def breslow_risk(t, e, eta_tr, eta_te, h):
    """Absolute risk by h from the Breslow baseline hazard on training predictors."""
    eta_tr = np.asarray(eta_tr, float)
    off = eta_tr.max()
    w = np.exp(eta_tr - off)
    h0 = 0.0
    for u in np.unique(t[(e == 1) & (t <= h)]):
        h0 += ((t == u) & (e == 1)).sum() / w[t >= u].sum()
    return 1.0 - np.exp(-h0 * np.exp(np.asarray(eta_te, float) - off))


def _xgb(x, t, e, cfg, seed):
    import xgboost as xgb
    m = xgb.XGBRegressor(**XGB_FIXED, **cfg, random_state=seed)
    m.fit(x, np.where(e == 1, t, -t))
    return m


def fit_predict_xgb(xtr_df, t, e, groups, xte_df, h, seed):
    t = np.maximum(t, 1e-3)
    folds = _inner_splits(e, groups, seed)
    preps = [Prep().fit(xtr_df.iloc[itr]) for itr, _ in folds]
    best = (-np.inf, None)
    for cfg in XGB_GRID:
        sc = []
        for (itr, ite), p in zip(folds, preps):
            m = _xgb(p.transform(xtr_df.iloc[itr]), t[itr], e[itr], cfg, seed)
            sc.append(_hc(t[ite], e[ite],
                          m.predict(p.transform(xtr_df.iloc[ite]), output_margin=True)))
        if np.mean(sc) > best[0]:
            best = (float(np.mean(sc)), cfg)
    cfg = best[1]
    prep = Prep().fit(xtr_df)
    xtr = prep.transform(xtr_df)
    m = _xgb(xtr, t, e, cfg, seed)
    risk = breslow_risk(t, e, m.predict(xtr, output_margin=True),
                        m.predict(prep.transform(xte_df), output_margin=True), h)
    return risk, dict(cfg)


def _cox_risk(d_tr, d_te, h):
    cph = CoxPHFitter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cph.fit(d_tr, duration_col="_time", event_col="_event")
    return 1.0 - cph.predict_survival_function(d_te, times=[h]).values[0]


def cv_once(s, feat, levels, ml_cols, h, seed, covs, groups=None, models=MODELS):
    """Out-of-fold risk at h (n x len(models)) and the tuned parameters per fold."""
    n = len(s)
    groups = np.arange(n) if groups is None else np.asarray(groups)
    risk = np.full((n, len(models)), np.nan)
    params = []
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    pid = s.index.values
    t_all = s["_time"].values.astype(float)
    e_all = s["_event"].values.astype(int)
    for fold, (tr, te) in enumerate(skf.split(np.zeros(n), e_all, groups)):
        sc = U.fit_scorer(feat.loc[np.unique(pid[tr])], levels)
        x_tr = U.apply_scorer(sc, feat.loc[pid[tr]]).set_index(np.arange(len(tr)))
        x_te = U.apply_scorer(sc, feat.loc[pid[te]]).set_index(np.arange(len(te)))
        d_tr = s.iloc[tr][["_time", "_event"] + covs].reset_index(drop=True)
        d_te = s.iloc[te][covs].reset_index(drop=True)
        t, e, g = t_all[tr], e_all[tr], groups[tr]
        fseed = seed * 10 + fold
        if any(m in models for m in "CD"):
            ml_tr = _ml_frame(s, feat, tr, covs, ml_cols)
            ml_te = _ml_frame(s, feat, te, covs, ml_cols)
        for j, m in enumerate(models):
            p = {}
            if m == "A":
                terms = ["g8_z", "gi_z"]
                r = _cox_risk(pd.concat([d_tr, x_tr[terms]], axis=1),
                              pd.concat([d_te, x_te[terms]], axis=1), h)
            elif m == "B":
                z_tr = U.facet_z(sc, feat.loc[pid[tr]]).set_index(np.arange(len(tr)))
                z_te = U.facet_z(sc, feat.loc[pid[te]]).set_index(np.arange(len(te)))
                r = _cox_risk(pd.concat([d_tr, x_tr[["g8_z"]], z_tr], axis=1),
                              pd.concat([d_te, x_te[["g8_z"]], z_te], axis=1), h)
            elif m == "C":
                r, p = fit_predict_coxnet(ml_tr, t, e, g, ml_te, h, len(covs) + 1, fseed)
            else:
                r, p = fit_predict_xgb(ml_tr, t, e, g, ml_te, h, fseed)
            risk[te, j] = r
            if p:
                params.append({"seed": seed, "fold": fold, "model": m, **p})
    return risk, params


def summarize(s, risk, h, models=MODELS):
    t, e = s["_time"].values.astype(float), s["_event"].values.astype(int)
    row = {}
    for j, m in enumerate(models):
        r = risk[:, j]
        row[f"{m}_c"] = concordance_index(t, -r, e)
        row[f"{m}_unoc"] = U.uno_c(t, e, r, h)
        row[f"{m}_brier"], row[f"{m}_ipa"] = U.brier_ipa(t, e, r, h)
        row[f"{m}_cslope"], row[f"{m}_oe"] = U.calib(t, e, r, h)
    for m in models[1:]:
        for met in D_METRICS:
            row[f"d_{met}_{m}_A"] = row[f"{m}_{met}"] - row[f"A_{met}"]
    return row


def boot_one(b, s, feat, levels, ml_cols, h, covs):
    rng = np.random.default_rng(SEED + 7919 * b)
    while True:
        ix = rng.integers(0, len(s), len(s))
        if s["_event"].values[ix].sum() >= 25:
            break
    sb = s.iloc[ix]
    try:
        risk, _ = cv_once(sb, feat, levels, ml_cols, h, SEED + b, covs, groups=ix)
        out = summarize(sb, risk, h)
        out["ok"] = 1
    except Exception as ex:  # noqa: BLE001 - recorded, not fatal
        out = {"ok": 0, "err": f"{type(ex).__name__}: {ex}"[:200]}
    out["b"] = b
    return out


def bootstrap(key, s, feat, levels, ml_cols, h, covs, B, workers, path):
    """B replicates checkpointed to `path`; resumes from the replicates on disk."""
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    have = set(done.loc[done["outcome"] == key, "b"].astype(int)) if len(done) else set()
    todo = [b for b in range(B) if b not in have]
    chunk = max(workers * 2, 20)
    for i in range(0, len(todo), chunk):
        res = Parallel(n_jobs=workers)(
            delayed(boot_one)(b, s, feat, levels, ml_cols, h, covs)
            for b in todo[i:i + chunk])
        out = pd.DataFrame(res)
        out["outcome"] = key
        old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
        pd.concat([old, out], ignore_index=True).to_csv(path, index=False)
        print(f"  [boot] {key}: {min(i + chunk, len(todo))}/{len(todo)}", flush=True)
    allb = pd.read_csv(path)
    return allb[(allb["outcome"] == key) & (allb["ok"] == 1)]


def holm(p):
    p = np.asarray(p, float)
    adj = np.empty_like(p)
    run = 0.0
    for i, k in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        adj[k] = run
    return adj
