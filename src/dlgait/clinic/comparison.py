"""Daily-living gait against clinic gait speed (the 8-ft usual-pace walk).

Matched cohort: participants whose first (baseline) recording carries both the wrist
recording and a clinic walk. Facet PC1 loadings are fit on the full cohort and read off
on the matched rows, so the measures are the published ones. The clinic walk is never
adjusted for device, season or wear days.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2, pearsonr, spearmanr

from dlgait.clinic import survival as sv
from dlgait.cohorts.map import load_visits
from dlgait.columns import AGE_COL, CLINIC_REF, COVARS, DEVICE_COL, ID_COL
from dlgait.config import Paths
from dlgait.facets import (DLGI_WEIGHTS, FACETS, REPORTED, attach_domain_scores,
                           baseline_pc1, resolve_facets, weighted_index)
from dlgait.stats.lmm import fit_aging

ANCHOR = "G8"
WRIST = FACETS + ["MI"]
OUTCOME_ORDER = ["mortality", "mobility_disability_binary", "parkinsonism_yn",
                 "cognitive_impairment"]
# (contrast, anchor keys, added keys): each measure alone, and each beyond the other
CONTRASTS = [("G8_alone", [], [ANCHOR]),
             ("MI_alone", [], ["MI"]),
             ("MI_beyond_G8", [ANCHOR], ["MI"]),
             ("G8_beyond_MI", ["MI"], [ANCHOR])]


def load_cohort(paths: Paths):
    """(df, long8, base8): the full recording table with every score, the matched
    cohort's clinic-walk visits, and its baseline rows."""
    df = load_visits(paths)
    df = df.dropna(subset=[ID_COL, AGE_COL] + COVARS + [DEVICE_COL]).copy()
    facets = resolve_facets(df, verbose=False)
    for key, cols in facets.items():
        df[f"pc_{key}"] = baseline_pc1(df, cols, orient_ref=CLINIC_REF)
    dom, present = attach_domain_scores(df, verbose=False)
    for k in present:
        df[f"pc_{k}"] = dom[f"pc_{k}"].reindex(df.index)
    df["pc_MI"] = weighted_index(df, {k: f"pc_{k}" for k in FACETS}, DLGI_WEIGHTS)
    df["pc_G8"] = df[CLINIC_REF]
    base8 = (df.sort_values(AGE_COL).groupby(ID_COL).head(1)
             .loc[lambda f: f[CLINIC_REF].notna()].copy())
    long8 = df[df[ID_COL].isin(set(base8[ID_COL])) & df[CLINIC_REF].notna()].copy()
    return df, long8, base8


def correlations(base8):
    """Pearson, Spearman and partial (age, sex, education) correlation of each wrist
    score with clinic gait speed at baseline, on one sample: the participants scorable on
    every reported measure (five facets, DLGI, physical activity)."""
    d = base8[base8[[f"pc_{k}" for k in REPORTED]].notna().all(axis=1)].copy()
    d["_age"] = d[AGE_COL]
    cov = ["_age"] + COVARS
    rows = []
    for key in WRIST:
        s = d[[f"pc_{key}", "pc_G8"] + cov].dropna()
        x, y = s[f"pc_{key}"], s["pc_G8"]
        r_p, p_p = pearsonr(x, y)
        r_s, p_s = spearmanr(x, y)
        rx = smf.ols("y ~ " + " + ".join(cov), s.assign(y=x)).fit().resid
        ry = smf.ols("y ~ " + " + ".join(cov), s.assign(y=y)).fit().resid
        r_par, p_par = pearsonr(rx, ry)
        rows.append({"key": key, "n": len(s), "pearson_r": r_p, "pearson_p": p_p,
                     "spearman_rho": r_s, "spearman_p": p_s,
                     "partial_r_age_sex_educ": r_par, "partial_p": p_par})
    return pd.DataFrame(rows)


def aging_slopes(long8, keys=(ANCHOR, "MI")):
    """Within-person aging slope (baseline SD per year) on the matched visits, under the
    standard covariate set (wrist measures carry device, season and wear days)."""
    rows = []
    for key in keys:
        col = CLINIC_REF if key == ANCHOR else f"pc_{key}"
        r = fit_aging(long8, col)
        rows.append({"key": key, "slope_sd_per_year": r["within_slope"],
                     "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "p": r["p"],
                     "n_obs": r["n_obs"], "n_subj": r["n_subj"], "n_long": r["n_long"],
                     "model": r["model"], "converged": r["converged"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# prognosis
# --------------------------------------------------------------------------- #
def outcome_samples(df, long8, paths: Paths, matched=True):
    """{outcome: frame}, one row per participant, carrying _time/_event, covariates, raw
    baseline scores and pc_G8_raw (baseline clinic walk). matched=True keeps the
    participants with a baseline clinic walk. Returns (samples, OutcomeData)."""
    od = sv.OutcomeData(df.copy(), paths.map.radc_long_followup)
    first_walk = long8.sort_values(AGE_COL).groupby(ID_COL)[CLINIC_REF].first()
    od.fit_base["pc_G8_raw"] = first_walk.reindex(od.fit_base.index)
    samples = {"mortality": od.mortality()}
    for oc in sv.INCIDENT_OUTCOMES:
        samples[oc] = od.incident(oc)
    if matched:
        samples = {k: s[s["pc_G8_raw"].notna()].copy() for k, s in samples.items()}
    return samples, od


def _z_on_sample(fixed, keys):
    out, zmap = {}, {}
    for k in keys:
        r = fixed[f"pc_{k}_raw"]
        sd = r.std()
        zmap[k] = f"pc_{k}_z"
        out[zmap[k]] = (r - r.mean()) / (sd if sd and np.isfinite(sd) else 1.0)
    return pd.DataFrame(out, index=fixed.index), zmap


def increment(fixed, wrist_extra, anchor_keys, add_keys):
    """Nested Cox (age, sex, education + recording covariates + anchor; add `add_keys`):
    HR per SD, LR p, and cross-validated c with and without the added measure."""
    cov_full = sv.COV + list(wrist_extra)
    zdf, zmap = _z_on_sample(fixed, list(dict.fromkeys(anchor_keys + add_keys)))
    sub = pd.concat([fixed[["_time", "_event"] + cov_full], zdf], axis=1)
    anchor_z = [zmap[k] for k in anchor_keys]
    add_z = [zmap[k] for k in add_keys]
    full = sv.cox(sub[["_time", "_event"] + cov_full + anchor_z + add_z])
    red = sv.cox(sub[["_time", "_event"] + cov_full + anchor_z])
    lr_p = float(chi2.sf(2 * (full.log_likelihood_ - red.log_likelihood_), df=len(add_z)))
    s = full.summary.loc[add_z[0]]
    cv_c, cv_cov, dc = sv.delta_c_row(sub, sv.COV + anchor_z, add_z,
                                      [c for c in cov_full if c not in sv.COV])
    return {"HR": float(np.exp(s["coef"])), "ci_lo": float(np.exp(s["coef lower 95%"])),
            "ci_hi": float(np.exp(s["coef upper 95%"])), "p": float(s["p"]),
            "ph_p": sv.ph_p(full, sub, add_z[0]), "lr_p": lr_p, "lr_df": len(add_z),
            "cv_c_index": cv_c, "cv_cov_c_index": cv_cov, **dc,
            "n": int(len(sub)), "events": int(sub["_event"].sum())}


def prognosis(samples, wrist_extra):
    rows = []
    for oc in OUTCOME_ORDER:
        fixed = samples[oc]
        for name, anc, add in CONTRASTS:
            rows.append({"outcome": oc, "contrast": name,
                         **increment(fixed, wrist_extra, anc, add)})
    return pd.DataFrame(rows)
