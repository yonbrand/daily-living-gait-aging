"""Supplementary Table 2: PC1 share of variance per block in MAP and NHANES, and how
well the MAP representation transfers to NHANES participants aged 65 and over.

  facets      PC1 share in MAP (baseline n = 1,023), NHANES 20+ and NHANES 65+; Tucker
              congruence of the NHANES 65+ and MAP loadings; correlation in NHANES 65+
              between the native score and the score with MAP loadings transported.
  DLGI        the same on the five facet scores (their PC1 sets the DLGI weights).
  non-gait    PA, sleep, circadian: winsorized at the baseline 1st/99th percentiles
              (no gross-outlier mask), PC1 on the first recording.
  MAP - 65+   participant bootstrap, 1,000 resamples, each cohort resampled
              independently. A resample's duplicated participants collapse to one row
              when the baseline sample is taken, as in the original analysis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from dlgait.cohorts.map import attach_season
from dlgait.cohorts.nhanes import (KEYS, build_scores, load_map_baseline, load_nhanes,
                                   transport_scores, tucker_phi)
from dlgait.columns import AGE_COL, CLINIC_REF, COVARS as MAP_COVARS, DEVICE_COL, ID_COL
from dlgait.config import load_paths
from dlgait.facets import (DOMAIN_DEFS, WINSOR_PREFIX, baseline_pc1, resolve_facets,
                           winsorize_baseline)
from dlgait.stats.lmm import baseline_z

FACETS5 = ["L1", "L2", "L3", "L4", "L5"]
DOMAINS = ["PA"]   # the one non-gait comparator the paper reports
N_BOOT = 1000
SEED_BLOCKS = 0          # facet and non-gait share differences
SEED_DLGI = 20261013     # DLGI share difference


# --- facet rows -------------------------------------------------------------------
def facet_congruence(paths=None, min_age=65):
    """Per facet (and the union "MI"): Tucker phi NHANES vs MAP, PC1 shares, and the
    native-vs-transported score correlation in NHANES age >= min_age."""
    paths = paths or load_paths()
    nh = load_nhanes(paths, min_age=min_age)
    ru = load_map_baseline(paths)
    nh_lv = resolve_facets(nh, verbose=False)
    ru_lv = resolve_facets(ru, verbose=False)
    ru_scores, ru_load, ru_var = build_scores(ru, ru_lv)
    nh_scores, nh_load, nh_var = build_scores(nh, nh_lv, ref_loadings=ru_load)
    tr, nshared = transport_scores(nh, ru_load)
    rows = []
    for key in KEYS:
        phi, n, r = tucker_phi(nh_load[key], ru_load[key])
        rows.append({"level": key, "tucker_phi": phi, "abs_phi": abs(phi),
                     "loading_pearson_r": r, "n_shared_features": n,
                     "pc1_var_nhanes": nh_var[key], "pc1_var_rush": ru_var[key],
                     "score_corr_independent_vs_transport":
                         float(nh_scores[key].corr(tr[key]))})
    return pd.DataFrame(rows)


def _rebase(ru):
    """Take the baseline rows of the (already baseline) MAP frame a second time, as the
    original bootstrap did: the re-sort reorders the 22 tied ages, which changes which
    rows each resample draws."""
    return ru.sort_values(AGE_COL).groupby(ID_COL, sort=False).head(1).reset_index(drop=True)


def _facet_shares(df, levels):
    g = dict(levels)
    g["MI"] = sum(levels.values(), [])
    out = {}
    for k, cols in g.items():
        _, var = baseline_pc1(df, cols, return_var=True)
        if var is not None:
            out[k] = var["pc1_var"]
    return out


def facet_share_difference(paths=None, n_boot=N_BOOT, seed=SEED_BLOCKS):
    """MAP minus NHANES 65+ PC1 share per facet with a participant-bootstrap CI."""
    paths = paths or load_paths()
    nh = load_nhanes(paths, min_age=65)
    ru = load_map_baseline(paths)
    nh_lv, ru_lv = resolve_facets(nh, verbose=False), resolve_facets(ru, verbose=False)
    nh, ru = nh.reset_index(drop=True), _rebase(ru)
    base_ru, base_nh = _facet_shares(ru, ru_lv), _facet_shares(nh, nh_lv)
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in KEYS}
    for _ in range(n_boot):
        r = _facet_shares(ru.iloc[rng.choice(len(ru), len(ru), True)]
                          .reset_index(drop=True), ru_lv)
        n = _facet_shares(nh.iloc[rng.choice(len(nh), len(nh), True)]
                          .reset_index(drop=True), nh_lv)
        for k in boot:
            if k in r and k in n:
                boot[k].append(r[k] - n[k])
    rows = []
    for k in KEYS:
        lo, hi = np.percentile(np.array(boot[k]), [2.5, 97.5])
        rows.append({"block": k, "map": base_ru[k], "nhanes65": base_nh[k],
                     "diff": base_ru[k] - base_nh[k], "ci_lo": lo, "ci_hi": hi,
                     "excludes_0": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


# --- DLGI row -----------------------------------------------------------------------
def _pc1(scores, standardize=True):
    x = scores[FACETS5].dropna()
    z = ((x - x.mean()) / x.std()).values if standardize else x.values
    p = PCA(n_components=len(FACETS5)).fit(z)
    load = p.components_[0]
    load = -load if load.sum() < 0 else load
    return (float(p.explained_variance_ratio_[0]), dict(zip(FACETS5, load)),
            {k: float(v / load.sum()) for k, v in zip(FACETS5, load)})


def _share_only(z):
    ev = np.linalg.eigvalsh(np.cov(z, rowvar=False))
    return float(ev[-1] / ev.sum())


def _zrows(scores):
    x = scores[FACETS5].dropna()
    return ((x - x.mean()) / x.std()).values


def _gait_index(scores, w):
    z = (scores[FACETS5] - scores[FACETS5].mean()) / scores[FACETS5].std()
    return sum(w[k] * z[k] for k in FACETS5)


def map_frame(paths=None):
    """MAP recordings complete on id, age, sex, education and device, with season (the
    frame the DLGI weights are fit on; n = 1,023 participants)."""
    paths = paths or load_paths()
    df = pd.read_csv(paths.map.visits, low_memory=False)
    df = df.dropna(subset=[ID_COL, AGE_COL, *MAP_COVARS, DEVICE_COL]).copy()
    return attach_season(df, paths)


def map_facet_baseline_scores(paths=None):
    """MAP facet scores on the baseline-SD ruler, first recording per participant."""
    df = map_frame(paths)
    levels = resolve_facets(df, verbose=False)
    z = {}
    for k in FACETS5:
        df[f"pc_{k}"] = baseline_pc1(df, levels[k], orient_ref=CLINIC_REF)
        z[k] = baseline_z(df, f"pc_{k}")
    z = pd.DataFrame(z, index=df.index)
    base = df.sort_values(AGE_COL).groupby(ID_COL).head(1).index
    return z.loc[base]


def dlgi_row(paths=None, n_boot=N_BOOT, seed=SEED_DLGI):
    """PC1 share among the five facet scores in MAP, NHANES 20+ and 65+; MAP - 65+ with
    an independent-per-cohort row bootstrap (facet loadings fixed); congruence of the
    five-facet loadings; and, in NHANES 65+, the correlation of the DLGI built natively
    with the DLGI built from MAP facet loadings and MAP weights."""
    paths = paths or load_paths()
    ru = load_map_baseline(paths, verbose=False)
    _, ru_load, _ = build_scores(ru, resolve_facets(ru, verbose=False))
    ru_s = map_facet_baseline_scores(paths)
    nh20 = load_nhanes(paths, min_age=20)
    nh65 = load_nhanes(paths, min_age=65)
    s20, _, _ = build_scores(nh20, resolve_facets(nh20, verbose=False), ref_loadings=ru_load)
    s65, _, _ = build_scores(nh65, resolve_facets(nh65, verbose=False), ref_loadings=ru_load)
    v_ru, l_ru, w_ru = _pc1(ru_s, standardize=False)
    v_20, _, _ = _pc1(s20)
    v_65, l_65, w_65 = _pc1(s65)
    phi, _, _ = tucker_phi(l_65, l_ru)
    tr, _ = transport_scores(nh65, ru_load)
    both = pd.concat([_gait_index(s65, w_65).rename("native"),
                      _gait_index(tr, w_ru).rename("transported")], axis=1).dropna()
    rng = np.random.default_rng(seed)
    za, zb = ru_s[FACETS5].dropna().values, _zrows(s65)
    diffs = np.array([_share_only(za[rng.integers(0, len(za), len(za))])
                      - _share_only(zb[rng.integers(0, len(zb), len(zb))])
                      for _ in range(n_boot)])
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return {"measure": "DLGI", "map": v_ru, "nhanes_20plus": v_20, "nhanes_65plus": v_65,
            "diff_map_minus_65": v_ru - v_65, "diff_lo": lo, "diff_hi": hi,
            "congruence_65": phi,
            "score_corr_65": float(both["native"].corr(both["transported"])),
            "n_map": len(za), "n_nhanes_20plus": int(s20[FACETS5].dropna().shape[0]),
            "n_nhanes_65": len(zb), "n_corr": len(both)}


# --- non-gait rows ------------------------------------------------------------------
def _domain_cols(df):
    have = set(df.columns)
    return {k: [c for c in v["cols"] if c in have] for k, v in DOMAIN_DEFS.items()}


def _domain_fits(df):
    """Winsorize (no gross-outlier mask), then PC1 per measure oriented on its anchor.
    Returns (df with w_ columns, {key: (score, info)})."""
    df = df.copy()
    blocks = _domain_cols(df)
    anchors = {k: v["anchor"] for k, v in DOMAIN_DEFS.items()}
    winsorize_baseline(df, sorted(set(sum(blocks.values(), []) + list(anchors.values()))))
    fits = {}
    for k in DOMAINS:
        fits[k] = baseline_pc1(df, [WINSOR_PREFIX + c for c in blocks[k]],
                               orient_ref=WINSOR_PREFIX + anchors[k], return_var=True)
    return df, fits


def _transport(df, load):
    shared = [c for c in load if c in df.columns]
    Z = df[shared].astype(float)
    empty = Z.isna().all(axis=1)
    Zz = ((Z - Z.mean()) / Z.std().replace(0, 1.0)).fillna(0.0)
    w = np.array([load[c] for c in shared], float)
    return pd.Series(Zz.values @ w, index=df.index).mask(empty)


def nongait_congruence(paths=None):
    """MAP (recordings of map_frame) vs NHANES 65+: PC1 shares, Tucker phi and the
    native-vs-transported score correlation for PA, sleep and circadian rhythm."""
    paths = paths or load_paths()
    _, ru_fit = _domain_fits(map_frame(paths))
    nh_w, nh_fit = _domain_fits(load_nhanes(paths, min_age=65))
    rows = []
    for k in DOMAINS:
        (_, v_ru), (s_nh, v_nh) = ru_fit[k], nh_fit[k]
        phi, n_shared, _ = tucker_phi(v_nh["loadings"], v_ru["loadings"])
        both = pd.concat([s_nh.rename("native"),
                          _transport(nh_w, v_ru["loadings"]).rename("transported")],
                         axis=1).dropna()
        rows.append({"measure": k, "pc1_map": v_ru["pc1_var"],
                     "pc1_nhanes65": v_nh["pc1_var"], "congruence_65": phi,
                     "score_corr_65": float(both["native"].corr(both["transported"])),
                     "n_shared_features": n_shared, "n_corr": len(both)})
    return pd.DataFrame(rows)


def _domain_shares(df):
    df = df.copy()
    doms = _domain_cols(df)
    winsorize_baseline(df, sorted(set(sum(doms.values(), []))))
    out = {}
    for k, c in doms.items():
        w = [WINSOR_PREFIX + x for x in c if WINSOR_PREFIX + x in df.columns]
        _, v = baseline_pc1(df, w, orient_ref=WINSOR_PREFIX + DOMAIN_DEFS[k]["anchor"],
                            return_var=True)
        if v is not None:
            out[k] = v["pc1_var"]
    return out


def nongait_share_difference(paths=None, n_boot=N_BOOT, seed=SEED_BLOCKS):
    """MAP baseline minus NHANES 65+ PC1 share for the non-gait measures, with a
    participant-bootstrap CI."""
    paths = paths or load_paths()
    nh = load_nhanes(paths, min_age=65).reset_index(drop=True)
    ru = _rebase(load_map_baseline(paths, verbose=False))
    base_ru, base_nh = _domain_shares(ru), _domain_shares(nh)
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in DOMAINS}
    for _ in range(n_boot):
        r = _domain_shares(ru.iloc[rng.choice(len(ru), len(ru), True)].reset_index(drop=True))
        n = _domain_shares(nh.iloc[rng.choice(len(nh), len(nh), True)].reset_index(drop=True))
        for k in boot:
            if k in r and k in n:
                boot[k].append(r[k] - n[k])
    rows = []
    for k in DOMAINS:
        lo, hi = np.percentile(np.array(boot[k]), [2.5, 97.5])
        rows.append({"domain": k, "map": base_ru[k], "nhanes65": base_nh[k],
                     "diff": base_ru[k] - base_nh[k], "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def nongait_share_20plus(paths=None):
    """NHANES 20+ PC1 share for the non-gait measures (Supplementary Table 2 column)."""
    return _domain_shares(load_nhanes(paths or load_paths(), min_age=20))
