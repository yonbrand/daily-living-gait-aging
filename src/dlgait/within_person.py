"""MAP descriptive structure and within-person aging of the facets and non-gait measures.

Covers: facet PC1 variance (Fig. 1, Supplementary Fig. S1), within-person slopes on one
common sample (Fig. 2, Extended Data Fig. 4 and Supplementary Fig. S3, Extended Data Table 1 and Supplementary Table S14), the
quadratic change-in-rate term (Extended Data Table 1), mutually adjusted facet slopes
(Supplementary Table S3), correlation structure (Extended Data Fig. 2), age and sex
correlations (Extended Data Fig. 3 and Supplementary Fig. S2), correlates of per-person slopes
(Supplementary Fig. S4) and the cross-sectional age gradients in NHANES and MAP
(Supplementary Fig. S5 and Extended Data Fig. 5).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm, spearmanr
from sklearn.decomposition import PCA
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.stats.multitest import multipletests

from dlgait.cohorts import nhanes as NH
from dlgait.cohorts.map import load_visits
from dlgait.columns import (AGE_COL, CLINIC_REF, COVARS, DEVICE_COL, ID_COL,
                            SEASON_COLS, WEAR_COL)
from dlgait.facets import (DLGI_WEIGHTS, DOMAIN_DEFS, DOMAINS, FACETS, GSI_WEIGHTS,
                           WINSOR_PREFIX, attach_domain_scores, baseline_pc1,
                           resolve_facets, weighted_index, winsorize_baseline)
from dlgait.stats.lmm import (add_within_between, baseline_z, fit_aging,
                              fit_within_between, sensor_covars)

# --- measures and labels -----------------------------------------------------------
MEASURES = [*FACETS, *DOMAINS, "MI", "GSI"]
GAIT_PANELS = [*FACETS, "MI"]                 # Fig. 2
NONGAIT_PANELS = [*DOMAINS, "GSI"]            # Supplementary Fig. S3
EXEMPLAR_PANELS = [*FACETS, *DOMAINS, "MI"]   # Extended Data Fig. 4 and Supplementary Fig. S5

TITLE = {"L1": "F1  performance", "L2": "F2  gait quantity",
         "L3": "F3  within-bout variability", "L4": "F4  bout-to-bout variability",
         "L5": "F5  distributional structure and stability", "MI": "DLGI",
         "GSI": "Global Sensor Index", "PA": "Physical activity", "SLEEP": "Sleep",
         "CIRC": "Circadian rest-activity rhythm"}
TABLE_LABEL = {k: " ".join(v.split()) for k, v in TITLE.items()}

# The metric drawn for each measure in Extended Data Fig. 4: its fastest-declining
# member on the full frame (largest |within-person slope|); the indices are themselves.
EXEMPLARS = {
    "L1": ("bout_gait_length_indirect_p90", "90th percentile of stride length"),
    "L2": ("daily_walking_median", "median daily walking duration"),
    "L3": ("l3cv_regularity_eldernet",
           "within-bout coefficient of\nvariation of gait regularity"),
    "L4": ("bout_total_steps_cv",
           "between-bout coefficient of\nvariation of step count"),
    "L5": ("dist_gait_length_indirect_shannon_entropy",
           "Shannon entropy of the daily\nstride-length distribution"),
    "MI": ("pc_MI", "PC1-weighted mean of the five gait facets"),
    "GSI": ("pc_GSI", "PC1-weighted mean of all eight measures"),
    "PA": (WINSOR_PREFIX + "tdpa_median", "total daily physical activity"),
    "SLEEP": (WINSOR_PREFIX + "rar_sri", "sleep regularity index"),
    "CIRC": (WINSOR_PREFIX + "rar_m10", "mean activity over the\nmost active 10 hours"),
}

NHANES_MIN_AGE = 20
NHANES_MAX_AGE = 79
XSEC_NHANES_MIN_AGE = 65   # Extended Data Fig. 5: NHANES scores refit on ages 65+
FRAC_NHANES = 0.55
FRAC_MAP = 0.60
MAP_XSEC_ADJ = ["C(device)", WEAR_COL, *SEASON_COLS, "msex", "educ"]
NHANES_XSEC_ADJ = ["msex", "educ", WEAR_COL]


# --- MAP frame and scores ----------------------------------------------------------
def load_map(paths=None):
    """Every MAP recording with complete id, age, sex and education, season attached."""
    df = load_visits(paths)
    return df.dropna(subset=[ID_COL, AGE_COL, *COVARS]).copy()


def add_facet_scores(df, verbose=False):
    """Add pc_L1..pc_L5 in place (resolve_facets also masks outliers and adds the
    l3cv_* columns). Returns the facet column lists."""
    facets = resolve_facets(df, verbose=verbose)
    for k in FACETS:
        s = baseline_pc1(df, facets[k])
        if s is not None:
            df[f"pc_{k}"] = s
    return facets


def score_map(df, mi_weights=DLGI_WEIGHTS, verbose=False):
    """Facet, non-gait and index scores on every recording. Returns a copy carrying
    pc_<block>, pc_MI, pc_GSI and the winsorized non-gait features.

    mi_weights: weights of pc_MI (the DLGI)."""
    add_facet_scores(df, verbose=verbose)
    pcs = {k: f"pc_{k}" for k in FACETS if f"pc_{k}" in df.columns}
    df["pc_MI"] = weighted_index(df, pcs, mi_weights)
    out, present = attach_domain_scores(df, verbose=verbose)
    cols = {k: f"pc_{k}" for k in GSI_WEIGHTS if f"pc_{k}" in out.columns}
    out["pc_GSI"] = weighted_index(out, cols, GSI_WEIGHTS)
    out["_years_in_study"] = out[AGE_COL] - out.groupby(ID_COL)[AGE_COL].transform("min")
    return out


def common_sample(df):
    """Recordings scorable on all eight blocks (pc_GSI is NaN wherever any is missing),
    so every within-person row is fit on one sample. The baseline-SD ruler then comes
    from this sample too."""
    return df[df["pc_GSI"].notna()].copy()


# --- within-person slopes ----------------------------------------------------------
def slope_rows(df, keys=MEASURES, cols=None, require_rs=True):
    """fit_aging for each measure. A fit that left the converged random-slope model is
    an error, not a number to report."""
    rows = []
    for k in keys:
        col = (cols or {}).get(k, f"pc_{k}")
        r = fit_aging(df, col)
        if r is None:
            raise RuntimeError(f"{k}: model did not return")
        if require_rs and (r["model"] != "mixedlm_rs" or not r["converged"]):
            raise RuntimeError(f"{k}: expected a converged mixedlm_rs, got "
                               f"{r['model']} converged={r['converged']}")
        rows.append({"measure": k, "column": col, **r})
    return pd.DataFrame(rows)


def change_in_rate(df, col):
    """Quadratic within-person age term (Mundlak-split age_dev^2) with between-person
    linear and quadratic age, sex, education, device, wear days and recording season;
    random slope on age_dev. Slopes are evaluated at the 10th and 90th percentile of
    age_dev."""
    sensor = sensor_covars(df, col)
    need = [col, AGE_COL, DEVICE_COL, ID_COL, *COVARS, *sensor]
    sub = df[need].dropna().copy()
    if sub.empty or sub[ID_COL].nunique() < 100:
        return None
    sub["age_bar"] = sub.groupby(ID_COL)[AGE_COL].transform("mean")
    sub["age_dev"] = sub[AGE_COL] - sub["age_bar"]
    sub["age_dev_sq"] = sub["age_dev"] ** 2
    sub["age_dev_sq_bar"] = sub.groupby(ID_COL)["age_dev_sq"].transform("mean")
    sub["age_dev_sq_dev"] = sub["age_dev_sq"] - sub["age_dev_sq_bar"]
    sub["age_bar_c"] = sub["age_bar"] - sub["age_bar"].mean()
    sub["age_bar_sq"] = sub["age_bar_c"] ** 2
    z = baseline_z(sub, col)
    if z is None:
        return None
    sub["_z"] = z
    terms = ["age_dev", "age_dev_sq_dev", "age_dev_sq_bar", "age_bar_c", "age_bar_sq",
             *COVARS, *sensor]
    if sub[DEVICE_COL].nunique() > 1:
        terms.append("C(device)")
    res, mtype, _ = fit_within_between("_z ~ " + " + ".join(terms), sub)
    if res is None or "age_dev_sq_dev" not in res.params.index:
        return None
    ci = res.conf_int()
    b_lin, b_q = res.params["age_dev"], res.params["age_dev_sq_dev"]
    lo_ad, hi_ad = np.percentile(sub["age_dev"], [10, 90])
    vc = sub.groupby(ID_COL).size()
    return {"model": mtype, "b_lin": b_lin, "curvature": b_q,
            "curv_lo": ci.loc["age_dev_sq_dev", 0], "curv_hi": ci.loc["age_dev_sq_dev", 1],
            "curv_p": res.pvalues["age_dev_sq_dev"],
            "age_dev_p10": lo_ad, "age_dev_p90": hi_ad,
            "slope_younger": b_lin + 2 * b_q * lo_ad,
            "slope_older": b_lin + 2 * b_q * hi_ad,
            "n_obs": len(sub), "n_subj": sub[ID_COL].nunique(),
            "n_subj_ge3": int((vc >= 3).sum())}


def mutual_adjustment(df):
    """Each facet's within-person slope alone and adjusted for the within- and
    between-person parts of the other four facet scores."""
    df = df.copy()
    pcs = {k: f"pc_{k}" for k in FACETS if f"pc_{k}" in df.columns}
    for k, col in pcs.items():
        df = add_within_between(df, col, f"wb_{k}")
    rows = []
    for k, col in pcs.items():
        adj = [c for o in pcs if o != k for c in (f"wb_{o}_dev", f"wb_{o}_bar")]
        u = fit_aging(df, col)
        a = fit_aging(df, col, adjusters=adj)
        if not (u and a):
            continue
        att = np.nan if abs(u["within_slope"]) < 1e-9 else \
            100 * (1 - a["within_slope"] / u["within_slope"])
        rows.append({"level": k, "unadj_slope": u["within_slope"], "unadj_p": u["p"],
                     "adj_all_slope": a["within_slope"], "adj_all_ci_lo": a["ci_lo"],
                     "adj_all_ci_hi": a["ci_hi"], "adj_all_p": a["p"],
                     "attenuation_pct": att})
    res = pd.DataFrame(rows)
    res["adj_all_q"] = multipletests(res["adj_all_p"], method="fdr_bh")[1]
    res["unique_aging"] = ((res["unadj_p"] < 0.05) & (res["adj_all_q"] < 0.05)
                           & (np.sign(res["adj_all_slope"]) == np.sign(res["unadj_slope"])))
    return res


def orient_feature(df, feat, pc_col):
    """Write sign * feat as __or_<feat>, the sign being that of corr(baseline_z(feat),
    pc_col) over rows where both are observed (default +1). Returns (column, sign)."""
    z = baseline_z(df, feat)
    if z is None:
        return None, None
    pair = (pd.DataFrame({"z": z.values, "pc": df[pc_col].values})
            .replace([np.inf, -np.inf], np.nan).dropna())
    sign = 1
    if len(pair) >= 3 and pair["z"].std() and pair["pc"].std():
        r = pair["z"].corr(pair["pc"])
        if np.isfinite(r) and r != 0:
            sign = 1 if r > 0 else -1
    col = f"__or_{feat}"
    df[col] = sign * df[feat]
    return col, sign


def exemplar_slopes(df):
    """Within-person slope of each measure's exemplar metric, oriented higher = better.
    Writes the oriented columns into df. Returns a table with the sign used."""
    rows = []
    for k in EXEMPLAR_PANELS:
        feat, label = EXEMPLARS[k]
        if k in ("MI", "GSI"):
            col, sign = feat, 1
        else:
            col, sign = orient_feature(df, feat, f"pc_{k}")
        r = fit_aging(df, col)
        rows.append({"measure": k, "feature": feat, "label": label, "column": col,
                     "sign": sign, **r})
    return pd.DataFrame(rows)


def centred_trajectories(df, col):
    """Baseline-SD score referenced to each participant's own first value:
    columns ID_COL, _yr (years in the study), _cz."""
    z = baseline_z(df, col)
    if z is None:
        return None
    t = pd.DataFrame({ID_COL: df[ID_COL].values, AGE_COL: df[AGE_COL].values,
                      "_yr": df["_years_in_study"].values, "_z": z.values}).dropna()
    z0 = (t.sort_values(AGE_COL).groupby(ID_COL).head(1)[[ID_COL, "_z"]]
          .rename(columns={"_z": "_z0"}))
    t = t.merge(z0, on=ID_COL)
    t["_cz"] = t["_z"] - t["_z0"]
    return t


def spaghetti_ids(df, n=70, seed=0):
    """The participants drawn as gray trajectories: n of those with 2+ recordings."""
    rng = np.random.RandomState(seed)
    multi = df.groupby(ID_COL).filter(lambda g: len(g) >= 2)[ID_COL].unique()
    return set(rng.choice(multi, size=min(n, len(multi)), replace=False))


# --- per-person slopes and their correlates (Supplementary Fig. S4) -----------------
def per_person_slopes(df, keys=MEASURES):
    """{measure: participant -> OLS slope (baseline SD per year) of the score after
    residualizing on sex, education, wear days and device}. Needs 2+ recordings
    spanning at least half a year."""
    extra = [WEAR_COL] if WEAR_COL in df.columns else []
    out = {}
    for k in keys:
        cols = [ID_COL, AGE_COL, DEVICE_COL, f"pc_{k}"] + COVARS + extra
        s = df[cols].dropna().copy()
        s["_z"] = baseline_z(s, f"pc_{k}")
        terms = COVARS + extra
        if s[DEVICE_COL].nunique() > 1:
            terms = terms + ["C(device)"]
        s["_r"] = smf.ols("_z ~ " + " + ".join(terms), s).fit().resid
        sl = {}
        for pid, g in s.groupby(ID_COL):
            x = g[AGE_COL].to_numpy(float)
            if len(g) < 2 or x.max() - x.min() < 0.5:
                continue
            sl[pid] = np.polyfit(x, g["_r"].to_numpy(float), 1)[0]
        out[k] = pd.Series(sl)
    return out


SLOPE_CORRELATES = ["age", "clinic walk", "sex (male)", "education"]


def slope_correlates(df):
    """Spearman correlation of each per-person slope with age at the first recording,
    baseline clinic gait speed, sex and education."""
    first = df.sort_values(AGE_COL).groupby(ID_COL).first()
    mods = pd.DataFrame({"age": first[AGE_COL], "clinic walk": first[CLINIC_REF],
                         "sex (male)": first["msex"], "education": first["educ"]})
    slopes = per_person_slopes(df)
    rows = []
    for k in MEASURES:
        for c in SLOPE_CORRELATES:
            d = pd.concat([slopes[k].rename("slope"), mods[c].rename("m")],
                          axis=1).dropna()
            if len(d) < 50:
                continue
            r, p = spearmanr(d["slope"], d["m"])
            rows.append({"measure": k, "correlate": c, "rho": r, "p": p, "n": len(d)})
    return pd.DataFrame(rows), max(len(s) for s in slopes.values())


# --- age and sex correlations (Extended Data Fig. 3 and Supplementary Fig. S2) --------------------------
AGE_SEX_KEYS = [*FACETS, "MI", *DOMAINS, "GSI"]
MIN_N = 30


def delta_rho(y, age, male):
    """rho(age) in men minus rho(age) in women, with a two-sided Fisher z test using the
    Bonett-Wright Spearman variance 1.06/(n-3). Never a ranked age x sex product."""
    rho, n = {}, {}
    for tag, mask in (("men", male == 1), ("women", male == 0)):
        d = pd.concat([y[mask], age[mask]], axis=1).dropna()
        if len(d) < MIN_N:
            return np.nan, np.nan, {}
        r = spearmanr(d.iloc[:, 0], d.iloc[:, 1]).statistic
        if not np.isfinite(r) or abs(r) >= 1:
            return np.nan, np.nan, {}
        rho[tag], n[tag] = float(r), len(d)
    se = np.sqrt(1.06 / (n["men"] - 3) + 1.06 / (n["women"] - 3))
    z = (np.arctanh(rho["men"]) - np.arctanh(rho["women"])) / se
    extra = {"rho_age_men": rho["men"], "n_men": n["men"],
             "rho_age_women": rho["women"], "n_women": n["women"]}
    return rho["men"] - rho["women"], float(2 * norm.sf(abs(z))), extra


def age_sex_block(frame, score_cols, cohort):
    """Spearman correlations with age and sex, and delta-rho, on the participants
    carrying every score (one row per participant)."""
    sc = [c for c in score_cols.values() if c in frame.columns]
    frame = frame[frame[sc].notna().all(axis=1)].copy()
    rows = []
    for key in AGE_SEX_KEYS:
        col = score_cols.get(key)
        if col is None:
            continue
        rec = {"cohort": cohort, "key": key, "method": "spearman",
               "n": int(frame[col].notna().sum())}
        for tag, pred in (("age", frame[AGE_COL]), ("sex", frame["msex"])):
            d = pd.concat([frame[col], pred], axis=1).dropna()
            if len(d) >= MIN_N:
                r, p = spearmanr(d.iloc[:, 0], d.iloc[:, 1])
                rec[f"r_{tag}"], rec[f"p_{tag}"] = float(r), float(p)
        male = frame["msex"] == 1
        rec["sex_diff_sd"] = float((frame.loc[male, col].mean()
                                    - frame.loc[~male, col].mean()) / frame[col].std())
        r, p, extra = delta_rho(frame[col], frame[AGE_COL], frame["msex"])
        rec.update(extra)
        if np.isfinite(r):
            rec["r_agexsex"], rec["p_agexsex"] = float(r), float(p)
        rows.append(rec)
    return pd.DataFrame(rows), len(frame), frame[AGE_COL]


def age_sex_map(df_scored):
    """MAP panel: first recording of each participant."""
    cols = {k: f"pc_{k}" for k in AGE_SEX_KEYS if f"pc_{k}" in df_scored.columns}
    base = df_scored.sort_values(AGE_COL).groupby(ID_COL).head(1).copy()
    return age_sex_block(base, cols, "MAP")


def age_sex_nhanes(paths=None, min_age=NHANES_MIN_AGE, max_age=NHANES_MAX_AGE):
    """NHANES panel: native facet PC1s (signs from baseline_pc1, no MAP alignment),
    DLGI on the frozen NHANES weights, native non-gait scores, GSI on the NHANES
    weights."""
    nh = NH.load_nhanes(paths, min_age=min_age, verbose=False)
    nh = nh[nh[AGE_COL] <= max_age].copy()
    facets = resolve_facets(nh, verbose=False)
    scores, _, _ = NH.build_scores(nh, facets)
    absent = [k for k in FACETS if k not in scores.columns or scores[k].isna().all()]
    if absent:
        raise RuntimeError(f"NHANES facets {absent} did not score")
    frame = NH.reweight_mi(scores)
    dom, present = attach_domain_scores(nh, verbose=False)
    for k in present:
        frame[k] = dom[f"pc_{k}"].reindex(frame.index)
    g = {k: k for k in [*FACETS, *present] if k in frame.columns}
    frame["GSI"] = weighted_index(frame, g, {k: NH.NHANES_GSI_WEIGHTS[k] for k in g})
    return age_sex_block(frame, {k: k for k in AGE_SEX_KEYS if k in frame.columns},
                         "NHANES")


# --- correlation structure (Extended Data Fig. 2) ----------------------------------
DEP_NAMES = {"L1": "Performance (F1)", "L2": "Gait quantity (F2)",
             "L3": "Within-bout var. (F3)", "L4": "Bout-to-bout var. (F4)",
             "L5": "Distribution & stability (F5)", "MI": "DLGI",
             "PA": "Physical activity", "SLEEP": "Sleep", "CIRC": "Circadian rhythm",
             "GSI": "Global Sensor Index"}


def _pc1_unmasked(df, base, cols, orient, ref_load=None):
    """PC1 fit on `base` and applied to `df`, as baseline_pc1 but without dropping
    rows that have no observed feature (they score at the mean). orient="clinic":
    positive with the clinic walk; "ref": positive Tucker phi with ref_load."""
    cols = [c for c in cols if c in df.columns]
    if len(cols) < 3:
        return None, None
    mu, sd = base[cols].mean(), base[cols].std().replace(0, 1.0)
    zb = ((base[cols] - mu) / sd).fillna(0.0)
    pca = PCA(n_components=min(3, len(cols))).fit(zb.values)
    zall = ((df[cols] - mu) / sd).fillna(0.0)
    s = pd.Series(pca.transform(zall.values)[:, 0], index=df.index)
    load = dict(zip(cols, pca.components_[0]))
    if orient == "clinic" and CLINIC_REF in df.columns:
        bp = pd.Series(pca.transform(zb.values)[:, 0], index=base.index)
        d = pd.concat([bp, base[CLINIC_REF]], axis=1).dropna()
        flip = len(d) > 50 and d.iloc[:, 0].corr(d.iloc[:, 1]) < 0
    elif orient == "ref" and ref_load:
        phi, _, _ = NH.tucker_phi(load, ref_load)
        flip = (s.corr(zall.mean(axis=1)) < 0) if not np.isfinite(phi) else phi < 0
    else:
        flip = s.corr(zall.mean(axis=1)) < 0
    if flip:
        s, load = -s, {c: -w for c, w in load.items()}
    return s, load


def correlation_matrix(df, ref_load=None, nhanes=False):
    """Complete-case correlation matrix of the five facets, the DLGI, the non-gait
    measures and the GSI on one row per participant. Returns (C, loadings, n)."""
    facets = resolve_facets(df, verbose=False)
    base = df if nhanes else df.sort_values(AGE_COL).groupby(ID_COL).head(1)
    orient = "ref" if ref_load else "clinic"
    cols, loadings = {}, {}
    for k in FACETS:
        s, load = _pc1_unmasked(df, base, facets[k], orient, (ref_load or {}).get(k))
        if s is None:
            continue
        df[f"c_{k}"] = s
        cols[k], loadings[k] = f"c_{k}", load
    if ref_load and set(cols) != set(ref_load):
        raise RuntimeError("facets did not all score")
    mi_w = ({k: NH.NHANES_MI_WEIGHTS[k] for k in cols} if nhanes else DLGI_WEIGHTS)
    df["c_MI"] = weighted_index(df, cols, mi_w)
    dom, present = attach_domain_scores(df, verbose=False)
    for k in present:
        df[f"c_{k}"] = dom[f"pc_{k}"].values
    g = {**cols, **{k: f"c_{k}" for k in present}}
    gw = ({k: NH.NHANES_GSI_WEIGHTS[k] for k in g} if nhanes else GSI_WEIGHTS)
    df["c_GSI"] = weighted_index(df, g, gw)
    names = [k for k in [*FACETS, "MI", *present, "GSI"]]
    m = df.loc[base.index, [f"c_{k}" for k in names]]
    m = m[m.notna().all(axis=1)]
    C = m.corr()
    C.index = C.columns = names
    return C, loadings, len(m)


# --- PC1 variance (Fig. 1, Supplementary Fig. S1) -----------------------------------
def facet_variance(df):
    """n_features, PC1 and PC1-3 variance share of each facet and of the union of all
    facet features (MAP baseline fit), plus the PC1 loadings."""
    facets = resolve_facets(df, verbose=False)
    groups = {**facets, "MI": sum(facets.values(), [])}
    var_rows, load_rows = [], []
    for k, cols in groups.items():
        _, v = baseline_pc1(df, cols, return_var=True)
        var_rows.append({"level": k, "n_features": v["n_features"],
                         "pc1_var": v["pc1_var"], "pc1to3_var": v["pc1to3_var"]})
        load_rows += [{"level": k, "feature": c, "pc1_loading": w}
                      for c, w in v["loadings"].items()]
    return pd.DataFrame(var_rows), pd.DataFrame(load_rows)


def domain_variance(df):
    """{domain: (n_features, PC1 variance share)}: winsorized at the baseline 1%/99%,
    no gross-outlier masking."""
    df = df.copy()
    blocks = {k: [c for c in v["cols"] if c in df.columns] for k, v in DOMAIN_DEFS.items()}
    winsorize_baseline(df, sorted(set(sum(blocks.values(), []))))
    out = {}
    for k, cols in blocks.items():
        _, v = baseline_pc1(df, [WINSOR_PREFIX + c for c in cols],
                            orient_ref=WINSOR_PREFIX + DOMAIN_DEFS[k]["anchor"],
                            return_var=True)
        if v is not None:
            out[k] = (v["n_features"], v["pc1_var"])
    return out


def nhanes_congruence(paths, map_baseline):
    """Facet PC1 variance in NHANES aged 65+ refit on the same features, with Tucker
    congruence to the MAP baseline loadings (the columns Fig. 1 reads)."""
    nh = NH.load_nhanes(paths, min_age=NH.MIN_AGE, verbose=False)
    ru_f = resolve_facets(map_baseline, verbose=False)
    _, ru_load, ru_var = NH.build_scores(map_baseline, ru_f)
    nh_f = resolve_facets(nh, verbose=False)
    _, nh_load, nh_var = NH.build_scores(nh, nh_f, ref_loadings=ru_load)
    rows = []
    for k in NH.KEYS:
        if k in nh_load and k in ru_load:
            phi, ns, r = NH.tucker_phi(nh_load[k], ru_load[k])
            rows.append({"level": k, "tucker_phi": phi, "abs_phi": abs(phi),
                         "loading_pearson_r": r, "n_shared_features": ns,
                         "pc1_var_nhanes": nh_var.get(k), "pc1_var_rush": ru_var.get(k)})
    return pd.DataFrame(rows)


# --- cross-sectional age gradients (Supplementary Fig. S5 and Extended Data Fig. 5) --------------------
def resid_lowess(frame, key, frac, adj_terms, clip=(2.5, 97.5)):
    """Age trajectory of `key` after partialling out `adj_terms` (sample mean added
    back), LOWESS-smoothed, shown over the clip age percentiles and referenced to 0 at
    the youngest age. Returns (x, y) or None."""
    raw = [t[2:-1] if t.startswith("C(") and t.endswith(")") else t for t in adj_terms]
    keep = [c for c in raw if c in frame.columns]
    terms = [t for t, c in zip(adj_terms, raw) if c in frame.columns]
    sub = frame[[key, AGE_COL, *keep]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(sub) < 100 or sub[key].nunique() < 10:
        return None
    rhs = " + ".join(terms) if terms else "1"
    r = smf.ols(f"Q('{key}') ~ {rhs}", sub).fit()
    y_adj = sub[key] - (r.fittedvalues - r.fittedvalues.mean())
    age = sub[AGE_COL].to_numpy(float)
    sm = lowess(y_adj.to_numpy(float), age, frac=frac, return_sorted=True)
    lo, hi = np.percentile(age, clip)
    m = (sm[:, 0] >= lo) & (sm[:, 0] <= hi)
    x, y = sm[m, 0], sm[m, 1]
    if len(x) < 2:
        return None
    return x, y - y[0]


def _restandardized_dlgi(scores):
    """DLGI on unit-SD facet columns with the MAP weights, restandardized to unit SD."""
    present = [k for k in FACETS if k in scores.columns]
    wsum = sum(DLGI_WEIGHTS[k] for k in present)
    mi = sum(DLGI_WEIGHTS[k] * scores[k] for k in present) / wsum
    sd = mi.std()
    scores = scores.copy()
    scores["MI"] = (mi - mi.mean()) / sd if sd else mi * np.nan
    return scores


def xsec_scores(paths, df_map, nhanes_min_age=NHANES_MIN_AGE):
    """Cross-sectional score frames: MAP first recordings (scored on that sample alone)
    and NHANES ages nhanes_min_age-79 refit natively with signs aligned to MAP, restricted
    to the participants scorable on every block. Returns (map_scores, nhanes_scores, nhanes)."""
    warnings.simplefilter("ignore")
    ru = df_map.sort_values(AGE_COL).groupby(ID_COL, sort=False).head(1).reset_index(drop=True)
    ru_f = resolve_facets(ru, verbose=False)
    ru_scores, ru_load, _ = NH.build_scores(ru, ru_f)
    ru_scores = _restandardized_dlgi(ru_scores)
    for c in [DEVICE_COL, WEAR_COL, *SEASON_COLS]:
        ru_scores[c] = ru[c].values
    ru_dom, ru_present = attach_domain_scores(ru, verbose=False)
    for k in ru_present:
        ru_scores[k] = ru_dom[f"pc_{k}"].values
    g = {k: k for k in [*FACETS, *ru_present] if k in ru_scores.columns}
    ru_scores["GSI"] = weighted_index(ru_scores, g, GSI_WEIGHTS)

    nh = NH.load_nhanes(paths, min_age=nhanes_min_age, verbose=False)
    nh_f = resolve_facets(nh, verbose=False)
    nh_scores, _, _ = NH.build_scores(nh, nh_f, ref_loadings=ru_load)
    nh_scores = NH.reweight_mi(nh_scores)
    nh, nh_present = attach_domain_scores(nh, verbose=False)
    for k in nh_present:
        nh_scores[k] = nh[f"pc_{k}"].values
    g = {k: k for k in [*FACETS, *nh_present] if k in nh_scores.columns}
    nh_scores["GSI"] = weighted_index(nh_scores, g,
                                      {k: NH.NHANES_GSI_WEIGHTS[k] for k in g})
    nh["GSI"] = nh_scores["GSI"].reindex(nh.index)
    nh_scores = nh_scores[nh_scores[AGE_COL] <= NHANES_MAX_AGE]
    blocks = [k for k in [*FACETS, *nh_present, "GSI"] if k in nh_scores.columns]
    keep = nh_scores[blocks].notna().all(axis=1)
    ids = set(nh_scores.loc[keep, ID_COL])
    nh_scores = nh_scores[keep].copy()
    nh = nh[nh[ID_COL].isin(ids)].copy()
    return ru_scores, nh_scores, nh


def xsec_curves(map_scores, nh_scores):
    """Extended Data Fig. 5 curves: long table cohort, measure, age, value."""
    rows = []
    for cohort, frame, frac, adj in (("NHANES", nh_scores, FRAC_NHANES, NHANES_XSEC_ADJ),
                                     ("MAP", map_scores, FRAC_MAP, MAP_XSEC_ADJ)):
        for k in MEASURES:
            if k not in frame.columns:
                continue
            tr = resid_lowess(frame, k, frac, adj)
            if tr is not None:
                rows.append(pd.DataFrame({"cohort": cohort, "measure": k,
                                          "age": tr[0], "value": tr[1]}))
    return pd.concat(rows, ignore_index=True)


def xsec_slope_rank(map_scores, nh_scores):
    """Adjusted cross-sectional age slope of each gait facet (SD per decade) in NHANES and
    MAP, and the Spearman correlation of the two facet orderings. Returns (table, rho)."""
    rows = []
    for k in FACETS:
        row = {"measure": k}
        for cohort, frame, adj in (("nhanes", nh_scores, NHANES_XSEC_ADJ),
                                   ("map", map_scores, MAP_XSEC_ADJ)):
            raw = [t[2:-1] if t.startswith("C(") and t.endswith(")") else t for t in adj]
            terms = [t for t, c in zip(adj, raw) if c in frame.columns]
            keep = [c for c in raw if c in frame.columns]
            sub = frame[[k, AGE_COL, *keep]].replace([np.inf, -np.inf], np.nan).dropna()
            r = smf.ols(f"Q('{k}') ~ {AGE_COL} + " + " + ".join(terms), sub).fit()
            row[f"slope_{cohort}"] = r.params[AGE_COL] * 10 / sub[k].std()
            row[f"n_{cohort}"] = len(sub)
        rows.append(row)
    table = pd.DataFrame(rows)
    return table, float(spearmanr(table["slope_nhanes"], table["slope_map"])[0])


# Readable metric names for the NHANES exemplar search (statistic first, metric after).
BASE_PRETTY = {
    "bout_speed": "gait speed", "bout_cadence": "cadence",
    "bout_gait_length": "direct stride length", "bout_gait_length_indirect": "stride length",
    "bout_arm_swing_amplitude": "arm-swing amplitude",
    "bout_regularity_eldernet": "gait regularity",
    "bout_regularity_sp": "gait regularity (spectral)", "bout_entropy": "gait entropy",
    "bout_dom_freq": "dominant gait frequency", "bout_duration_sec": "bout duration",
    "bout_total_steps": "steps per bout", "daily_step_count": "daily step count",
    "daily_walking": "daily walking time", "daily_n_bouts": "# walking bouts/day",
    "daily_n_bouts_gt30s": "# walking bouts >30s/day",
    "daily_n_bouts_gt60s": "# walking bouts >60s/day",
}
DOMAIN_METRIC_LABEL = {
    "tdpa": "total daily physical activity", "rar_sri": "sleep regularity index",
    "rar_m10": "mean activity over the\nmost active 10 hours",
    "rar_l5": "mean activity over the\nleast active 5 hours",
    "rar_ra": "relative amplitude of the\nrest-activity rhythm",
    "rar_is": "interdaily stability of the\nrest-activity rhythm",
    "rar_iv": "intradaily variability of the\nrest-activity rhythm",
    "sleep_spt_hours": "sleep period", "sleep_tst_hours": "total sleep time",
    "sleep_waso_hours": "wake after sleep onset",
    "sleep_sleep_efficiency": "sleep efficiency", "sleep_awakenings": "number of awakenings",
    "sleep_frag_index": "sleep fragmentation index",
}
STAT_PHRASE = {
    "median": "median {m}", "mean": "mean {m}", "p10": "10th percentile of {m}",
    "p90": "90th percentile of {m}", "min": "minimum of {m}", "max": "maximum of {m}",
    "iqr": "interquartile range of {m}", "range": "range of {m}",
    "skewness": "skewness of {m}", "kurtosis": "kurtosis of {m}",
    "cv": "{scale} coefficient of variation of {m}",
    "std": "{scale} standard deviation of {m}",
}


def _metric_label(stem):
    if stem in DOMAIN_METRIC_LABEL:
        return DOMAIN_METRIC_LABEL[stem]
    if "bout_" + stem in BASE_PRETTY:
        return BASE_PRETTY["bout_" + stem]
    return BASE_PRETTY.get(stem, stem.replace("_", " ")).replace(
        "gait length indirect", "stride length")


def feature_label(feat):
    """Readable name of a raw feature column, statistic first."""
    raw = feat[len(WINSOR_PREFIX):] if feat.startswith(WINSOR_PREFIX) else feat
    if raw in DOMAIN_METRIC_LABEL:
        return DOMAIN_METRIC_LABEL[raw]
    if raw.startswith("dist_") and raw.endswith("_shannon_entropy"):
        m = _metric_label(raw[len("dist_"):-len("_shannon_entropy")])
        parts = m.split(" ")
        m = "-".join(parts) if len(parts) == 2 else m
        return f"Shannon entropy of the daily {m} distribution"
    if raw.startswith("l3cv_"):
        return "within-bout coefficient of variation of " + _metric_label(raw[5:])
    stem, _, stat = raw.rpartition("_")
    if stat in STAT_PHRASE and stem:
        scale = ("between-bout" if stem.startswith("bout_") else
                 "night-to-night" if stem.startswith("sleep_") else "day-to-day")
        return STAT_PHRASE[stat].format(m=_metric_label(stem), scale=scale)
    return _metric_label(raw)


def nhanes_exemplars(nh, nh_scores):
    """For each block, the member feature with the steepest NHANES cross-sectional age
    slope (z ~ age + sex + education + wear days, oriented by the block score), and
    its adjusted LOWESS age trajectory; the DLGI is its own score. Returns
    (selection table, curves)."""
    frame = nh[nh[AGE_COL] <= NHANES_MAX_AGE].copy()
    facets = resolve_facets(frame, verbose=False)
    lvl = {k: nh_scores[k] for k in [*FACETS, *DOMAINS, "MI", "GSI"]
           if k in nh_scores.columns and nh_scores[k].notna().any()}
    members = {k: list(v) for k, v in facets.items()}
    for k, v in DOMAIN_DEFS.items():
        members[k] = [WINSOR_PREFIX + c for c in v["cols"]
                      if WINSOR_PREFIX + c in frame.columns]
    sel, curves = [], []
    for key in [*FACETS, *DOMAINS, "MI", "GSI"]:
        if key not in lvl:
            continue
        if key in ("MI", "GSI"):
            col = f"__ex_{key}"
            frame[col] = lvl[key].reindex(frame.index).values
            feat, slope = key, np.nan
            lab = EXEMPLARS[key][1]
        else:
            lv = lvl[key].reindex(frame.index)
            best = None
            for feat in members.get(key, []):
                if feat not in frame.columns:
                    continue
                z = baseline_z(frame, feat)
                if z is None:
                    continue
                pair = pd.DataFrame({"z": z.values, "lv": lv.values}).replace(
                    [np.inf, -np.inf], np.nan).dropna()
                sign = 1
                if len(pair) >= 3 and pair["z"].std() and pair["lv"].std():
                    r = pair["z"].corr(pair["lv"])
                    if np.isfinite(r) and r < 0:
                        sign = -1
                zo = sign * z
                d = pd.DataFrame({"zo": zo.values, "age": frame[AGE_COL].values,
                                  "msex": frame["msex"].values, "educ": frame["educ"].values,
                                  WEAR_COL: frame[WEAR_COL].values}).replace(
                    [np.inf, -np.inf], np.nan).dropna()
                if len(d) < 100:
                    continue
                s = smf.ols(f"zo ~ age + msex + educ + {WEAR_COL}", d).fit().params["age"]
                if best is None or s < best[1]:
                    best = (feat, s, zo)
            if best is None:
                continue
            feat, slope, zo = best
            col, lab = f"__ex_{key}", feature_label(feat)
            frame[col] = zo.values
        tr = resid_lowess(frame, col, FRAC_NHANES, NHANES_XSEC_ADJ)
        if tr is None:
            continue
        sel.append({"measure": key, "feature": feat, "label": lab, "age_slope": slope,
                    "net_change": tr[1][-1], "oldest_age": float(np.max(tr[0]))})
        curves.append(pd.DataFrame({"measure": key, "age": tr[0], "value": tr[1]}))
    return pd.DataFrame(sel), pd.concat(curves, ignore_index=True)
