"""Clinical utility of the DLGI relative to a comparator (clinic gait speed, total daily
physical activity, gait quantity or daily step count), with every score fit inside the
training folds.

Cox models M0 age+sex+education, M1 +comparator, M2 +DLGI, M3 +both. Twenty repeats of
stratified five-fold CV give out-of-fold risk at the horizon (mortality 5 y, mobility
disability 3 y); Harrell and Uno c, IPCW Brier / IPA, calibration slope, O/E and net
benefit are computed per repeat and averaged. CIs come from a participant bootstrap
that reruns the whole fold-internal pipeline (one CV pass per replicate, seeded per
replicate, duplicates kept in one fold).
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold

from dlgait.columns import AGE_COL, CLINIC_REF, ID_COL
from dlgait.facets import (DOMAIN_DEFS, FACETS, GROSS_OUTLIER_MULT, WINSOR_Q,
                           resolve_facets)

HORIZON = {"mortality": 5.0, "mobility_disability_binary": 3.0}
MODELS = {"M0": [], "M1": ["cmp_z"], "M2": ["gi_z"], "M3": ["cmp_z", "gi_z"]}
# (model with, model without): DLGI beyond the comparator, comparator beyond the DLGI,
# DLGI instead of the comparator
CONTRASTS = [("M3", "M1", "dlgi_beyond_cmp"), ("M3", "M2", "cmp_beyond_dlgi"),
             ("M2", "M1", "dlgi_instead_of_cmp")]
REPORT_THR = [0.20, 0.30, 0.40]
MIN_FLAG = 10
DELTA_METRICS = ["c", "unoc", "brier", "ipa"] + [f"nb{int(p * 100)}" for p in REPORT_THR]
COMPARATORS = ["clinic", "pa", "gq", "steps"]
PA_COLS = list(DOMAIN_DEFS["PA"]["cols"])
PA_ANCHOR = DOMAIN_DEFS["PA"]["anchor"]
STEP_COL = "daily_step_count_median"
SEED = 20261012
REPEATS = 20
BOOT = 500


# --------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------- #
def baseline_features(df):
    """(feat, levels): first-recording facet features, clinic walk and the raw activity
    inputs (raw_<col>) for every participant, indexed by participant."""
    facets = resolve_facets(df, verbose=False)
    cols = sorted({c for k in FACETS for c in facets[k] if c in df.columns})
    first = df.sort_values(AGE_COL).groupby(ID_COL).head(1).set_index(ID_COL)
    feat = first[cols + [CLINIC_REF]].copy()
    for c in PA_COLS + [STEP_COL]:
        feat["raw_" + c] = first[c]
    return feat, {k: [c for c in facets[k] if c in feat.columns] for k in FACETS}


# --------------------------------------------------------------------------- #
# fold-internal scorers (fit on training baselines, apply anywhere)
# --------------------------------------------------------------------------- #
def fit_scorer(ftr, levels):
    """Facet PC1s, DLGI weights (PC1 loadings of the train facet scores) and the
    standardization of the DLGI and the clinic walk, all on the training rows."""
    p = {"lv": {}}
    for k in FACETS:
        cols = levels[k]
        empty = ftr[cols].isna().all(axis=1)
        base = ftr.loc[~empty, cols]
        mu, sd = base.mean(), base.std().replace(0, 1.0)
        zb = ((base - mu) / sd).fillna(0.0)
        pca = PCA(n_components=min(3, len(cols))).fit(zb.values)
        s = pd.Series(pca.transform(zb.values)[:, 0], index=base.index)
        d = pd.concat([s, ftr.loc[base.index, CLINIC_REF]], axis=1).dropna()
        sign = -1.0 if (len(d) > 50 and d.iloc[:, 0].corr(d.iloc[:, 1]) < 0) else 1.0
        s = sign * s
        p["lv"][k] = dict(cols=cols, mu=mu, sd=sd, pca=pca, sign=sign,
                          zm=float(s.mean()), zs=float(s.std()) or 1.0)
    z = facet_z(p, ftr)
    load = PCA(n_components=len(FACETS)).fit(z.dropna().values).components_[0]
    if load.sum() < 0:
        load = -load
    if (load < 0).any():
        raise RuntimeError(f"negative DLGI loading in a training fold: {load}")
    p["w"] = {k: float(v / load.sum()) for k, v in zip(FACETS, load)}
    gi = _combine(z, p["w"])
    p["gi_m"], p["gi_s"] = float(gi.mean()), float(gi.std()) or 1.0
    g8 = ftr[CLINIC_REF]
    p["g8_m"], p["g8_s"] = float(g8.mean()), float(g8.std()) or 1.0
    return p


def facet_z(p, f):
    out = {}
    for k, q in p["lv"].items():
        x = f[q["cols"]]
        empty = x.isna().all(axis=1)
        s = q["sign"] * pd.Series(
            q["pca"].transform(((x - q["mu"]) / q["sd"]).fillna(0.0).values)[:, 0],
            index=f.index)
        out[k] = ((s - q["zm"]) / q["zs"]).mask(empty)
    return pd.DataFrame(out)


def _combine(z, w):
    return sum(w[k] * z[k] for k in FACETS) / sum(w.values())


def apply_scorer(p, f):
    gi = _combine(facet_z(p, f), p["w"])
    return pd.DataFrame({"gi_z": (gi - p["gi_m"]) / p["gi_s"],
                         "g8_z": (f[CLINIC_REF] - p["g8_m"]) / p["g8_s"]}, index=f.index)


def fit_pa(ftr, sc=None):
    """Total daily physical activity score: gross-outlier mask, 1% winsorization, PC1 of
    the four level statistics oriented to tdpa_median, all fit on train."""
    x = ftr[["raw_" + c for c in PA_COLS]].copy()
    x.columns = PA_COLS
    p99 = x.quantile(0.99)
    gross = {c: GROSS_OUTLIER_MULT * p99[c] for c in PA_COLS
             if np.isfinite(p99[c]) and p99[c] > 0}
    for c, v in gross.items():
        x.loc[x[c] > v, c] = np.nan
    lo, hi = x.quantile(WINSOR_Q), x.quantile(1.0 - WINSOR_Q)
    x = x.clip(lo, hi, axis=1)
    base = x[~x.isna().all(axis=1)]
    mu, sd = base.mean(), base.std().replace(0, 1.0)
    zb = ((base - mu) / sd).fillna(0.0)
    pca = PCA(n_components=min(3, len(PA_COLS))).fit(zb.values)
    s = pd.Series(pca.transform(zb.values)[:, 0], index=base.index)
    d = pd.concat([s, base[PA_ANCHOR]], axis=1).dropna()
    sign = -1.0 if d.iloc[:, 0].corr(d.iloc[:, 1]) < 0 else 1.0
    s = sign * s
    return dict(gross=gross, lo=lo, hi=hi, mu=mu, sd=sd, pca=pca, sign=sign,
                zm=float(s.mean()), zs=float(s.std()) or 1.0)


def apply_pa(p, f):
    x = f[["raw_" + c for c in PA_COLS]].copy()
    x.columns = PA_COLS
    for c, v in p["gross"].items():
        x.loc[x[c] > v, c] = np.nan
    x = x.clip(p["lo"], p["hi"], axis=1)
    empty = x.isna().all(axis=1)
    s = p["sign"] * pd.Series(
        p["pca"].transform(((x - p["mu"]) / p["sd"]).fillna(0.0).values)[:, 0],
        index=f.index)
    return ((s - p["zm"]) / p["zs"]).mask(empty)


def fit_steps(ftr, sc=None):
    x = ftr["raw_" + STEP_COL]
    lo, hi = x.quantile(WINSOR_Q), x.quantile(1.0 - WINSOR_Q)
    xc = x.clip(lo, hi)
    return dict(lo=lo, hi=hi, m=float(xc.mean()), s=float(xc.std()) or 1.0)


def apply_steps(p, f):
    return (f["raw_" + STEP_COL].clip(p["lo"], p["hi"]) - p["m"]) / p["s"]


def fit_gq(ftr, sc):
    """Gait quantity is the F2 score of the fold's own facet scorer."""
    return {"lv": {"L2": sc["lv"]["L2"]}}


def apply_gq(p, f):
    return facet_z(p, f)["L2"]


SCORERS = {"pa": (fit_pa, apply_pa), "gq": (fit_gq, apply_gq),
           "steps": (fit_steps, apply_steps)}


def _design(sc, cp, comp, f):
    x = apply_scorer(sc, f)
    if comp == "clinic":
        return pd.DataFrame({"gi_z": x["gi_z"], "cmp_z": x["g8_z"]}, index=f.index)
    x = x[["gi_z"]].copy()
    x["cmp_z"] = SCORERS[comp][1](cp, f).values
    return x


# --------------------------------------------------------------------------- #
# one cross-validation pass
# --------------------------------------------------------------------------- #
def cv_once(s, feat, levels, comp, horizon, seed, covs, groups=None):
    """Out-of-fold risk at `horizon` (n x 4 models). `groups` keeps bootstrap
    duplicates in one fold."""
    n = len(s)
    groups = np.arange(n) if groups is None else groups
    risk = np.full((n, len(MODELS)), np.nan)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    pid = s.index.values
    for tr, te in skf.split(np.zeros(n), s["_event"].values, groups):
        ftr = feat.loc[np.unique(pid[tr])]
        sc = fit_scorer(ftr, levels)
        cp = None if comp == "clinic" else SCORERS[comp][0](ftr, sc)
        x_tr = _design(sc, cp, comp, feat.loc[pid[tr]]).set_index(np.arange(len(tr)))
        x_te = _design(sc, cp, comp, feat.loc[pid[te]]).set_index(np.arange(len(te)))
        if comp != "clinic" and (x_tr.isna().any().any() or x_te.isna().any().any()):
            raise RuntimeError("missing score in a fold")
        d_tr = s.iloc[tr][["_time", "_event"] + covs].reset_index(drop=True)
        d_te = s.iloc[te][covs].reset_index(drop=True)
        for j, terms in enumerate(MODELS.values()):
            cph = CoxPHFitter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cph.fit(pd.concat([d_tr, x_tr[terms]], axis=1),
                        duration_col="_time", event_col="_event")
            sf = cph.predict_survival_function(pd.concat([d_te, x_te[terms]], axis=1),
                                               times=[horizon])
            risk[te, j] = 1.0 - sf.values[0]
    return risk


# --------------------------------------------------------------------------- #
# metrics on out-of-fold risks
# --------------------------------------------------------------------------- #
def _km_at(t, e, h):
    if len(t) == 0:
        return np.nan
    return float(KaplanMeierFitter().fit(t, e).survival_function_at_times(h).iloc[0])


def _G(gkm, x):
    return np.clip(gkm.survival_function_at_times(x).values, 1e-3, None)


def brier_ipa(t, e, r, h):
    """IPCW Brier score at h and IPA against the Kaplan-Meier null model."""
    gkm = KaplanMeierFitter().fit(t, 1 - e)
    case = (t <= h) & (e == 1)
    ctrl = t > h
    w = np.zeros(len(t))
    w[case] = 1.0 / _G(gkm, t[case] - 1e-9)
    w[ctrl] = 1.0 / _G(gkm, np.full(ctrl.sum(), h))
    surv = 1.0 - r
    b = float(np.mean(w * np.where(case, surv ** 2, (1.0 - surv) ** 2)))
    r0 = 1.0 - _km_at(t, e, h)
    b0 = float(np.mean(w * np.where(case, (1 - r0) ** 2, r0 ** 2)))
    return b, 1.0 - b / b0


def uno_c(t, e, r, h):
    from sksurv.metrics import concordance_index_ipcw
    y = np.array(list(zip(e.astype(bool), t)), dtype=[("e", bool), ("t", float)])
    return float(concordance_index_ipcw(y, y, r, tau=h)[0])


def calib(t, e, r, h):
    """Calibration slope (Cox on cloglog risk) and observed/expected at h."""
    lp = np.log(-np.log(np.clip(1.0 - r, 1e-9, 1 - 1e-9)))
    cph = CoxPHFitter().fit(pd.DataFrame({"_time": t, "_event": e, "lp": lp}),
                            duration_col="_time", event_col="_event")
    return float(cph.params_["lp"]), (1.0 - _km_at(t, e, h)) / float(np.mean(r))


def net_benefit(t, e, r, h, thresholds):
    n = len(t)
    out = []
    for pt in thresholds:
        flag = r >= pt
        if flag.sum() < MIN_FLAG:
            out.append(np.nan)
            continue
        rf = 1.0 - _km_at(t[flag], e[flag], h)
        out.append(rf * flag.sum() / n - (1 - rf) * flag.sum() / n * pt / (1 - pt))
    return np.array(out)


def summarize(s, risk, h):
    t, e = s["_time"].values.astype(float), s["_event"].values.astype(int)
    row = {}
    for j, m in enumerate(MODELS):
        r = risk[:, j]
        row[f"{m}_c"] = concordance_index(t, -r, e)
        row[f"{m}_unoc"] = uno_c(t, e, r, h)
        row[f"{m}_brier"], row[f"{m}_ipa"] = brier_ipa(t, e, r, h)
        row[f"{m}_cslope"], row[f"{m}_oe"] = calib(t, e, r, h)
        for pt, v in zip(REPORT_THR, net_benefit(t, e, r, h, REPORT_THR)):
            row[f"{m}_nb{int(pt * 100)}"] = v
    for a, b, _ in CONTRASTS:
        for met in DELTA_METRICS:
            row[f"d_{met}_{a}_{b}"] = row[f"{a}_{met}"] - row[f"{b}_{met}"]
    return row


# --------------------------------------------------------------------------- #
# point estimates and bootstrap
# --------------------------------------------------------------------------- #
def point_estimates(s, feat, levels, comp, h, covs, repeats=REPEATS, workers=1):
    risks = Parallel(n_jobs=workers)(
        delayed(cv_once)(s, feat, levels, comp, h, SEED + 1000 + r, covs)
        for r in range(repeats))
    return pd.DataFrame([summarize(s, r, h) for r in risks]).mean().to_dict()


def boot_one(b, s, feat, levels, comp, h, covs):
    rng = np.random.default_rng(SEED + 7919 * b)
    while True:
        ix = rng.integers(0, len(s), len(s))
        if s["_event"].values[ix].sum() >= 25:
            break
    sb = s.iloc[ix]
    try:
        out = summarize(sb, cv_once(sb, feat, levels, comp, h, SEED + b, covs, groups=ix),
                        h)
        out["ok"] = 1
    except Exception as ex:  # noqa: BLE001 - recorded, not fatal
        out = {"ok": 0, "err": f"{type(ex).__name__}: {ex}"[:200]}
    out["b"] = b
    return out


def bootstrap(key, comp, s, feat, levels, h, covs, B, workers, path):
    """B replicates, checkpointed to `path` (rows tagged by outcome and comparator)."""
    tag = f"{key}|{comp}"
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    have = set(done.loc[done["tag"] == tag, "b"].astype(int)) if len(done) else set()
    todo = [b for b in range(B) if b not in have]
    chunk = max(workers * 2, 20)
    for i in range(0, len(todo), chunk):
        res = Parallel(n_jobs=workers)(delayed(boot_one)(b, s, feat, levels, comp, h, covs)
                                       for b in todo[i:i + chunk])
        out = pd.DataFrame(res)
        out["tag"] = tag
        old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
        pd.concat([old, out], ignore_index=True).to_csv(path, index=False)
        print(f"  [boot] {tag}: {min(i + chunk, len(todo))}/{len(todo)}", flush=True)
    allb = pd.read_csv(path)
    return allb[(allb["tag"] == tag) & (allb["ok"] == 1)]


def contrast_rows(key, comp, h, prim, bt):
    rows = []
    for a, b, lab in CONTRASTS:
        for met in DELTA_METRICS:
            col = f"d_{met}_{a}_{b}"
            v = bt[col].dropna()
            rows.append({"outcome": key, "comparator": comp, "contrast": lab,
                         "metric": met, "horizon": h, "before": prim[f"{b}_{met}"],
                         "after": prim[f"{a}_{met}"], "delta": prim[col],
                         "lo": float(v.quantile(0.025)), "hi": float(v.quantile(0.975)),
                         "p_boot": float(min(1.0, 2 * min((v <= 0).mean(),
                                                          (v >= 0).mean()))),
                         "boot_ok": int(len(v))})
    return rows
