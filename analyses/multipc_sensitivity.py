"""Facet discrimination with enough components for 80% of variance (Supplementary
Table 16).

Per outcome and facet, on the outcome's common sample and the published 5-fold split:
  a  the published PC1 score (fit on all baseline participants)
  b  PC1 refit within each training fold
  c  the first k components refit within each training fold, k pre-specified per facet
     as the smallest number reaching 80% of the facet's baseline variance
Models carry age, sex, education, season, wear days and device. The b versus c change
in cross-validated c is tested by the paired participant bootstrap.

Writes results/multipc_sensitivity/multipc_sensitivity.csv.

    python -m analyses.multipc_sensitivity
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sklearn.decomposition import PCA

from analyses.incremental_ladder import samples
from analyses.map_incident import load_cohort
from dlgait.columns import ID_COL
from dlgait.config import load_paths
from dlgait.facets import FACETS, resolve_facets
from dlgait.outcomes.cox import (CV_K, CV_SEED, boot_delta_c, c_from_risk,
                                 cv_oof_risk)
from dlgait.outcomes.scores import COV, prepare_base

K80 = {"L1": 5, "L2": 2, "L3": 2, "L4": 5, "L5": 7}
NFEAT = {"L1": 24, "L2": 7, "L3": 5, "L4": 10, "L5": 24}


def _folds(n):
    return np.array_split(np.random.RandomState(CV_SEED).permutation(n), CV_K)


def _scores(X, k, train_idx):
    """k component scores; standardization and loadings from the training rows only,
    missing values set to 0 after standardization."""
    F = X[np.asarray(train_idx)]
    if np.isnan(F).all(axis=0).any():
        raise RuntimeError("a feature is entirely missing among the training rows")
    mu = np.nanmean(F, axis=0)
    sd = np.nanstd(F, axis=0, ddof=1)
    if (~np.isfinite(sd) | (sd == 0)).any():
        raise RuntimeError("a feature has no variance among the training rows")
    pca = PCA(n_components=k).fit(np.nan_to_num((F - mu) / sd))
    return pca.transform(np.nan_to_num((X - mu) / sd))


def run(paths):
    df = load_cohort(paths)
    facets = resolve_facets(df, verbose=False)
    pb = prepare_base(df, paths)
    cov = list(COV) + list(pb.wrist_extra)
    base = df.sort_values("fu_year").groupby(ID_COL).head(1).set_index(ID_COL)
    rows = []
    for oc, fixed in samples(pb, df, paths):
        sub = fixed.copy()
        n = len(sub)
        folds = _folds(n)
        ids = list(sub.index)
        for fac in FACETS:
            feats = [c for c in facets[fac] if c in base.columns]
            if len(feats) != NFEAT[fac]:
                raise RuntimeError(f"{fac}: {len(feats)} features, k fixed for {NFEAT[fac]}")
            X = base.loc[ids, feats].to_numpy(dtype=float)
            k = K80[fac]
            sa = sub.copy()
            sa["pc1_pub"] = sa[f"pc_{fac}_raw"]
            risk_a = cv_oof_risk(sa, cov + ["pc1_pub"])
            risk_b, risk_c = np.full(n, np.nan), np.full(n, np.nan)
            for f in range(CV_K):
                te = folds[f]
                tr = np.concatenate([folds[j] for j in range(CV_K) if j != f])
                for kk, dest in ((1, risk_b), (k, risk_c)):
                    S = _scores(X, kk, tr)
                    cols = [f"mp_{j}" for j in range(kk)]
                    tmp = sub.copy()
                    for j, c in enumerate(cols):
                        tmp[c] = S[:, j]
                    T = tmp[["_time", "_event"] + cov + cols].reset_index(drop=True)
                    cph = CoxPHFitter()
                    cph.fit(T.iloc[tr], duration_col="_time", event_col="_event")
                    dest[te] = np.asarray(cph.predict_partial_hazard(
                        T.iloc[te][cov + cols]), dtype=float).ravel()
            d, lo, hi, p, nb = boot_delta_c(sub["_time"], sub["_event"], risk_c, risk_b)
            rows.append({"outcome": oc, "facet": fac, "n": n,
                         "events": int(sub["_event"].sum()), "n_features": len(feats),
                         "k": k, "c_a_pc1_full": c_from_risk(sub, risk_a),
                         "c_b_pc1_fold": c_from_risk(sub, risk_b),
                         "c_c_multipc_fold": c_from_risk(sub, risk_c),
                         "delta_c_multipc_vs_pc1": d, "dc_lo": lo, "dc_hi": hi,
                         "dc_p": p, "dc_draws": nb})
            print(f"  {oc:28s} {fac} k={k} b={rows[-1]['c_b_pc1_fold']:.4f} "
                  f"c={rows[-1]['c_c_multipc_fold']:.4f}")
    return pd.DataFrame(rows)


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    res = run(paths)
    out = paths.results / "multipc_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "multipc_sensitivity.csv", index=False)
    print(f"[out] {out / 'multipc_sensitivity.csv'}")


if __name__ == "__main__":
    main()
