"""The five gait facets and the physical-activity comparator.

Facets (internal keys L1-L5; printed numbers in brackets follow the manuscript):
  L1 gait bout characteristics (F2)  median, P10 and P90 of eight bout metrics
  L2 gait quantity (F1)              seven daily walking counts and durations
  L3 within-bout variability (F3)    within-bout SD / bout median (scale-free CV)
  L4 bout-to-bout variability (F4)   across-bout CV of ten bout metrics
  L5 distribution shape and day-to-day variability (F5)
                                     distribution shape and stability of four core metrics
Non-gait measure: PA (total daily physical activity). SLEEP and CIRC definitions are kept
for the extraction outputs but are not scored.

Every block is scored as the PC1 of its standardized features, with loadings fit on each
participant's first recording and applied to all recordings, oriented so that higher is
better. The DLGI (Daily-Living Gait Index, internal key MI) is the PC1-loading-weighted
mean of the five facet scores on the baseline-SD ruler.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from dlgait.columns import AGE_COL, CLINIC_REF, ID_COL
from dlgait.stats.lmm import baseline_z

FACETS = ["L1", "L2", "L3", "L4", "L5"]
# The paper reports one non-gait comparator, total daily physical activity. Sleep and the
# circadian rhythm are still extracted (DOMAIN_DEFS keeps their definitions) but are not
# scored, reported, or used to define any sample.
DOMAINS = ["PA"]
BLOCKS = FACETS + DOMAINS
# Every common sample ("scorable on every wrist-derived measure") is defined on the
# measures the paper reports: the five facets, the DLGI and physical activity.
REPORTED = [*FACETS, "MI", "PA"]

CORE4 = ["speed", "cadence", "gait_length_indirect", "regularity_eldernet"]
L1_METRICS = ["speed", "cadence", "gait_length_indirect", "arm_swing_amplitude",
              "regularity_eldernet", "regularity_sp", "entropy", "dom_freq"]
L2_FAMILIES = ["daily_walking", "daily_step_count", "daily_n_bouts", "daily_n_bouts_gt30s",
               "daily_n_bouts_gt60s", "bout_duration_sec", "bout_total_steps"]
L3_METRICS = ["speed", "cadence", "gait_length_indirect", "regularity_eldernet",
              "arm_swing_amplitude"]
L4_METRICS = ["speed", "cadence", "gait_length_indirect", "regularity_eldernet",
              "regularity_sp", "arm_swing_amplitude", "entropy", "dom_freq",
              "duration_sec", "total_steps"]

# Frozen DLGI and GSI weights: PC1 loadings over the block scores on the MAP baseline
# sample (n = 1,023), normalized to sum to 1. Re-derived by analyses/index_weights.py.
DLGI_WEIGHTS = {"L1": 0.19010918376918937, "L2": 0.19302774497617944,
                "L3": 0.20507629119603343, "L4": 0.19318857898320307,
                "L5": 0.21859820107539463}
GSI_WEIGHTS = {"L1": 0.14522235559030963, "L2": 0.14172067356229354,
               "L3": 0.13618007462645013, "L4": 0.12729959370924765,
               "L5": 0.1538433902554471, "PA": 0.11762734870667091,
               "SLEEP": 0.08065834054782214, "CIRC": 0.097448223001759}

# --- non-gait measures --------------------------------------------------------------
STATS = ["median", "mean", "std", "p10", "p90", "range", "iqr", "kurtosis",
         "skewness", "cv"]
SLEEP_METRICS = ["spt_hours", "tst_hours", "waso_hours", "sleep_efficiency",
                 "awakenings", "frag_index"]
RAR_METRICS = ["rar_is", "rar_iv", "rar_l5", "rar_m10", "rar_ra"]
PA_LEVEL_STATS = ["median", "mean", "p10", "p90"]
DOMAIN_DEFS = {
    "PA": {"cols": [f"tdpa_{s}" for s in PA_LEVEL_STATS], "anchor": "tdpa_median"},
    "SLEEP": {"cols": [f"sleep_{m}_{s}" for m in SLEEP_METRICS for s in STATS]
                      + ["rar_sri"],
              "anchor": "sleep_sleep_efficiency_median"},
    "CIRC": {"cols": list(RAR_METRICS), "anchor": "rar_ra"},
}
WINSOR_Q = 0.01
WINSOR_PREFIX = "w_"
GROSS_OUTLIER_MULT = 3.0
MIN_FEATURES = 3


def baseline_rows(df, id_col=ID_COL, age_col=AGE_COL):
    """Each participant's first recording (in a cross-sectional cohort: every row)."""
    return df.sort_values(age_col).groupby(id_col).head(1)


def mask_gross_outliers(df, cols, id_col=ID_COL, age_col=AGE_COL,
                        mult=GROSS_OUTLIER_MULT, verbose=True):
    """Set to NaN, in place, any value above `mult` x the baseline 99th percentile of
    its column (extraction artefacts). Returns the number of cells masked."""
    base = baseline_rows(df, id_col, age_col)
    n = 0
    for c in cols:
        if c not in df.columns:
            continue
        hi = base[c].quantile(0.99)
        if not np.isfinite(hi) or hi <= 0:
            continue
        bad = df[c] > mult * hi
        k = int(bad.sum())
        if k:
            df.loc[bad, c] = np.nan
            n += k
            if verbose:
                print(f"  [outlier guard] {c}: masked {k} value(s) above "
                      f"{mult:g}x the baseline 99th percentile")
    return n


def l3_as_cv(df, verbose=False):
    """Add l3cv_<m> = within-bout SD / |bout median| columns in place; return names."""
    made = []
    for m in L3_METRICS:
        vv, med = f"var_var_{m}_median", f"bout_{m}_median"
        if vv not in df.columns or med not in df.columns:
            continue
        denom = df[med].abs()
        bad = ~np.isfinite(denom) | (denom <= 0)
        new = f"l3cv_{m}"
        df[new] = (df[vv] / denom.mask(bad)).replace([np.inf, -np.inf], np.nan)
        made.append(new)
    if verbose:
        print(f"  [l3cv] L3 as CV: {len(made)} features")
    return made


def resolve_facets(df, id_col=ID_COL, age_col=AGE_COL, verbose=True):
    """Return {facet: [columns present in df]}. Adds the l3cv_* columns to `df` and
    applies the gross-outlier guard to the facet features, both in place."""
    cols = set(df.columns)

    def present(names):
        return [c for c in names if c in cols]

    l1 = present([f"bout_{m}_median" for m in L1_METRICS]
                 + [f"bout_{m}_p10" for m in L1_METRICS]
                 + [f"bout_{m}_p90" for m in L1_METRICS])
    l2 = present([f"{fam}_median" for fam in L2_FAMILIES])
    l3 = l3_as_cv(df)
    l4 = present([f"bout_{m}_cv" for m in L4_METRICS])
    l5 = []
    for m in CORE4:
        l5 += present([f"dist_{m}_dip_stat", f"dist_{m}_shannon_entropy",
                       f"dist_{m}_wasserstein_to_normal",
                       f"stability_{m}_mean_wasserstein"])
    for m in CORE4:
        l5 += present([f"bout_{m}_l_skewness", f"bout_{m}_l_kurtosis"])
    facets = {"L1": l1, "L2": l2, "L3": l3, "L4": l4, "L5": l5}
    mask_gross_outliers(df, sorted({c for v in facets.values() for c in v}),
                        id_col, age_col, verbose=verbose)
    return facets


def baseline_pc1(df, cols, orient_ref=CLINIC_REF, id_col=ID_COL, age_col=AGE_COL,
                 return_var=False, min_features=3):
    """PC1 of the standardized `cols`, loadings fit on each participant's first row
    and applied to every row, sign set so the baseline score correlates positively
    with `orient_ref`. Partially observed rows are mean-imputed; rows with no observed
    feature are NaN. Returns a Series, or (Series, info) with return_var=True."""
    cols = [c for c in cols if c in df.columns]
    if len(cols) < min_features:
        return (None, None) if return_var else None
    empty = df[cols].isna().all(axis=1)
    base = baseline_rows(df, id_col, age_col)
    base = base[~empty.loc[base.index].values]
    k = min(3, len(cols))
    if len(base) < k:
        return (None, None) if return_var else None
    mu, sd = base[cols].mean(), base[cols].std().replace(0, 1.0)
    zb = ((base[cols] - mu) / sd).fillna(0.0)
    pca = PCA(n_components=k).fit(zb.values)
    zall = ((df[cols] - mu) / sd).fillna(0.0)
    s = pd.Series(pca.transform(zall.values)[:, 0], index=df.index)
    sign, anchor_r = 1.0, np.nan
    if orient_ref is not None and orient_ref in df.columns:
        base_pc = pd.Series(pca.transform(zb.values)[:, 0], index=base.index)
        d = pd.concat([base_pc, base[orient_ref]], axis=1).dropna()
        if len(d) > 50:
            anchor_r = float(d.iloc[:, 0].corr(d.iloc[:, 1]))
            if np.isfinite(anchor_r) and anchor_r < 0:
                sign = -1.0
    s = (sign * s).mask(empty)
    if return_var:
        evr = pca.explained_variance_ratio_
        info = {"n_features": len(cols), "pc1_var": float(evr[0]),
                "pc1to3_var": float(np.sum(evr[:3])), "anchor_r": sign * anchor_r,
                "loadings": {c: float(w) for c, w in zip(cols, sign * pca.components_[0])}}
        return s, info
    return s


def winsorize_baseline(df, cols, id_col=ID_COL, age_col=AGE_COL, q=WINSOR_Q,
                       prefix=WINSOR_PREFIX):
    """Add `<prefix><col>` copies clipped at the baseline q / 1-q quantiles."""
    base = baseline_rows(df, id_col, age_col)
    made = []
    for c in cols:
        if c not in df.columns:
            continue
        lo, hi = base[c].quantile([q, 1.0 - q])
        if not (np.isfinite(lo) and np.isfinite(hi)):
            df[prefix + c] = df[c]
        else:
            df[prefix + c] = df[c].clip(lo, hi)
        made.append(prefix + c)
    return made


def attach_domain_scores(df, id_col=ID_COL, age_col=AGE_COL, prefix="pc_",
                         defs=None, verbose=True):
    """Score the non-gait measures on a COPY of `df`: gross-outlier guard, baseline
    winsorization at 1%, baseline-fit PC1 oriented on the measure's anchor, unit SD on
    the baseline sample. Returns (df_copy, present_keys)."""
    defs = {k: DOMAIN_DEFS[k] for k in DOMAINS} if defs is None else defs
    df = df.copy()
    have = set(df.columns)
    blocks = {k: [c for c in v["cols"] if c in have] for k, v in defs.items()}
    short = {k: len(v) for k, v in blocks.items() if len(v) < MIN_FEATURES}
    if short:
        raise RuntimeError(f"non-gait features missing from the frame: {short}")
    anchors = {k: v["anchor"] for k, v in defs.items()}
    wanted = sorted(set(sum(blocks.values(), []) + list(anchors.values())))
    mask_gross_outliers(df, wanted, id_col, age_col, verbose=verbose)
    winsorize_baseline(df, wanted, id_col, age_col)
    blocks = {k: [WINSOR_PREFIX + c for c in v] for k, v in blocks.items()}
    anchors = {k: WINSOR_PREFIX + a for k, a in anchors.items()}
    base = baseline_rows(df, id_col, age_col)
    present = []
    for key in defs:
        s = baseline_pc1(df, blocks[key], orient_ref=anchors[key], id_col=id_col,
                         age_col=age_col, min_features=MIN_FEATURES)
        if s is None:
            continue
        bsd, bmu = float(s.loc[base.index].std()), float(s.loc[base.index].mean())
        df[prefix + key] = (s - bmu) / bsd if bsd else s * np.nan
        present.append(key)
    return df, present


def weighted_index(df, score_cols, weights):
    """Weighted mean of baseline-SD z-scored block scores; weights renormalized over the
    blocks present. `score_cols` maps block key -> column. None if nothing usable."""
    parts, wsum = [], 0.0
    for key, w in weights.items():
        col = score_cols.get(key)
        if col is None or col not in df.columns:
            continue
        z = baseline_z(df, col)
        if z is None:
            continue
        parts.append(w * z)
        wsum += w
    if not parts or wsum == 0:
        return None
    return sum(parts) / wsum


def pc1_loading_weights(df, score_cols, keys=None, min_baseline=100):
    """PC1 loadings over baseline-SD z-scored block scores on the baseline sample,
    oriented positive and normalized to sum 1. Returns (weights, info)."""
    keys = keys or [k for k in score_cols if score_cols[k] in df.columns]
    if len(keys) < 3:
        raise RuntimeError(f"only {len(keys)} blocks; PC1 weights need 3")
    z = pd.DataFrame({k: baseline_z(df, score_cols[k]) for k in keys}, index=df.index)
    base = df.sort_values(AGE_COL).groupby(ID_COL).head(1).index
    zb = z.loc[base].replace([np.inf, -np.inf], np.nan).dropna()
    if len(zb) < min_baseline:
        raise RuntimeError(f"only {len(zb)} complete baseline rows")
    pca = PCA(n_components=min(len(keys), zb.shape[1])).fit(zb.values)
    load = pca.components_[0]
    if load.sum() < 0:
        load = -load
    if (load < 0).any() or abs(load.sum()) < 1e-6:
        raise RuntimeError("PC1 loadings are not all positive")
    w = {k: float(v / load.sum()) for k, v in zip(keys, load)}
    info = {"n_baseline": int(len(zb)), "pc1_var": float(pca.explained_variance_ratio_[0]),
            "pc1to2_var": float(pca.explained_variance_ratio_[:2].sum())}
    return w, info
