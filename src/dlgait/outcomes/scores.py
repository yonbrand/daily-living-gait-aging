"""Baseline predictor frames for the outcome models.

Two constructions, as in the manuscript:

prepare_base          incident outcomes, the incremental ladder, the multi-component and
                      follow-up-period sensitivities. Facet scores are the baseline-fit
                      PC1 over all recordings (dlgait.facets.baseline_pc1), read off at
                      each participant's first recording.
mortality_score_frame Table 2 mortality column. Every block is a PC1 fit on the
                      one-row-per-participant first-recording frame (pc1_frame).

In both, the DLGI and GSI are the frozen PC1-loading-weighted means of the block
scores z-scored on the sample, and each predictor is standardized again on the
analysis sample before entering a Cox model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from dlgait.columns import (AGE_COL, CLINIC_REF, COVARS, DEVICE_COL, ID_COL,
                            SEASON_COLS, WEAR_COL)
from dlgait.facets import (DLGI_WEIGHTS, DOMAINS, FACETS, GSI_WEIGHTS,
                           attach_domain_scores, baseline_pc1, resolve_facets)
from dlgait.outcomes.survival import load_clinical_panel, mortality_frame

COV = ["base_age_c", "msex", "educ"]
# (key, z column, label); keys index the facet / index / non-gait blocks
PREDICTORS = [("MI", "pc_MI_z", "DLGI"), ("GSI", "pc_GSI_z", "Global Sensor Index"),
              ("L1", "pc_L1_z", "F1"), ("L2", "pc_L2_z", "F2"), ("L3", "pc_L3_z", "F3"),
              ("L4", "pc_L4_z", "F4"), ("L5", "pc_L5_z", "F5"),
              ("PA", "pc_PA_z", "Physical activity"), ("SLEEP", "pc_SLEEP_z", "Sleep"),
              ("CIRC", "pc_CIRC_z", "Circadian rest-activity rhythm")]


def raw_col(key):
    return f"pc_{key}_raw"


def _wmean_of_z(parts, weights):
    """Weighted mean of sample-z-scored columns, weights renormalized over `parts`."""
    keys = [k for k in weights if k in parts]
    wsum = sum(weights[k] for k in keys)
    acc = 0.0
    for k in keys:
        r = parts[k]
        sd = r.std()
        acc = acc + weights[k] * (r - r.mean()) / (sd if sd and np.isfinite(sd) else 1.0)
    return acc / wsum


@dataclass
class PredictorBase:
    """frame: one row per participant (index ID_COL) with the raw baseline scores
    (pc_<key>_raw), COV and the wrist covariates; callers may add columns to it.
    full: the same plus every column of the first recording."""
    frame: pd.DataFrame
    full: pd.DataFrame
    panel: pd.DataFrame
    wrist_extra: list = field(default_factory=list)
    raw_cols: list = field(default_factory=list)
    cov: list = field(default_factory=lambda: list(COV))


def prepare_base(df, paths):
    """Build the first-recording predictor frame from the visit table `df` (season
    attached, rows missing id/age/sex/education/device dropped). resolve_facets is
    applied to `df` in place, as the scores require."""
    panel = load_clinical_panel(df, paths.map.radc_long_followup)
    order = df.sort_values([ID_COL, AGE_COL])
    first = order.groupby(ID_COL).head(1).set_index(ID_COL).copy()
    first["first_age"] = first[AGE_COL]
    base = first[first[COVARS + ["first_age"]].notna().all(axis=1)].copy()
    base["base_age_c"] = base["first_age"] - base["first_age"].mean()

    facets = resolve_facets(df, verbose=False)
    first_idx = order.groupby(ID_COL).head(1).index
    ids = df.loc[first_idx, ID_COL].values
    for k, cols in facets.items():
        s = baseline_pc1(df, cols, orient_ref=CLINIC_REF)
        if s is None:
            continue
        bs = s.loc[first_idx]
        bs.index = ids
        base[raw_col(k)] = bs.reindex(base.index)
    present = [k for k in FACETS if raw_col(k) in base.columns]
    if present:
        base[raw_col("MI")] = _wmean_of_z({k: base[raw_col(k)] for k in present},
                                          DLGI_WEIGHTS)
    dom_df, dom_present = attach_domain_scores(df, ID_COL, AGE_COL, verbose=False)
    for k in dom_present:
        ds = dom_df[f"pc_{k}"].loc[first_idx]
        ds.index = ids
        base[raw_col(k)] = ds.reindex(base.index)
    gsi_present = [k for k in GSI_WEIGHTS if raw_col(k) in base.columns]
    if len(gsi_present) >= 3:
        base[raw_col("GSI")] = _wmean_of_z({k: base[raw_col(k)] for k in gsi_present},
                                           GSI_WEIGHTS)
    base[DEVICE_COL] = order.groupby(ID_COL).head(1).set_index(ID_COL)[
        DEVICE_COL].reindex(base.index)
    for k, _, _ in PREDICTORS:
        rc = raw_col(k)
        if rc in base.columns:
            r = base[rc]
            sd = r.std()
            base[f"pc_{k}_z"] = (r - r.mean()) / (sd if sd and np.isfinite(sd) else 1.0)

    dev = pd.get_dummies(base[DEVICE_COL].astype("category"), prefix="dev",
                         drop_first=True).astype(float)
    for c in dev.columns:
        base[c] = dev[c].values
    wrist_extra = list(SEASON_COLS) + [WEAR_COL] + list(dev.columns)
    raw_cols = [raw_col(k) for k, _, _ in PREDICTORS if raw_col(k) in base.columns]
    frame = base[raw_cols + COV + wrist_extra].copy()
    return PredictorBase(frame=frame, full=base, panel=panel, wrist_extra=wrist_extra,
                         raw_cols=raw_cols)


def pc1_frame(frame, cols, clinic=CLINIC_REF):
    """PC1 over a one-row-per-participant frame, oriented positive with `clinic`.
    Partially observed rows are mean-imputed; rows with no observed feature are NaN
    and excluded from the fit."""
    cols = [c for c in cols if c in frame.columns]
    empty = frame[cols].isna().all(axis=1)
    if int((~empty).sum()) < 1:
        return pd.Series(np.nan, index=frame.index)
    Z = (frame[cols] - frame[cols].mean()) / frame[cols].std().replace(0, 1.0)
    Z = Z.fillna(0.0)
    keep = (~empty).values
    p = PCA(n_components=1).fit(Z.values[keep])
    s = pd.Series(p.transform(Z.values)[:, 0], index=frame.index)
    d = pd.concat([s[~empty], frame.loc[~empty, clinic]], axis=1).dropna()
    if len(d) > 50 and d.iloc[:, 0].corr(d.iloc[:, 1]) < 0:
        s = -s
    return s.mask(empty)


# block key -> z column of the mortality frame
MORT_Z = {"L1": "Performance_z", "L2": "Volume_z", "L3": "Within-bout_z",
          "L4": "Bout-to-bout_z", "L5": "Organization_z", "MI": "MI_z",
          "PA": "PA_z", "SLEEP": "SLEEP_z", "CIRC": "CIRC_z", "GSI": "GSI_z"}


def mortality_score_frame(df, paths, facets):
    """Per-participant mortality frame for Table 2: mortality_frame with first-recording
    block scores (pc1_frame), the DLGI and GSI, centred age and wear days and device
    dummies, restricted to participants scorable on every block. `df` is the visit
    table with season attached; `facets` is resolve_facets applied to it.
    Returns (frame, extra_cov), extra_cov being the wrist covariates."""
    frame = mortality_frame(df, paths.map.radc_long_followup)
    frame["base_age_c"] = frame["first_age"] - frame["first_age"].mean()
    frame["wear_days_c"] = frame[WEAR_COL] - frame[WEAR_COL].mean()
    dev = pd.get_dummies(frame[DEVICE_COL].astype("category"), prefix="dev",
                         drop_first=True).astype(float)
    for c in dev.columns:
        frame[c] = dev[c].values
    z = {}
    for k in FACETS:
        s = pc1_frame(frame, facets[k])
        sd = s.std()
        z[k] = (s - s.mean()) / (sd if sd and np.isfinite(sd) else 1.0)
    present = [k for k in FACETS if k in z]
    wsum = sum(DLGI_WEIGHTS[k] for k in present) or 1.0
    mi = sum(DLGI_WEIGHTS[k] * z[k] for k in present) / wsum
    frame["MI_z"] = (mi - mi.mean()) / (mi.std() or 1.0)
    for k in present:
        frame[MORT_Z[k]] = z[k]
    dom_src, dom_present = attach_domain_scores(frame.reset_index(), ID_COL, "first_age",
                                                verbose=False)
    for k in dom_present:
        s = dom_src[f"pc_{k}"]
        frame[f"{k}_z"] = ((s - s.mean()) / (s.std() or 1.0)).values
    parts = {**{k: z[k] for k in present}, **{k: frame[f"{k}_z"] for k in dom_present}}
    parts = {k: v for k, v in parts.items() if k in GSI_WEIGHTS}
    wsum_g = sum(GSI_WEIGHTS[k] for k in parts) or 1.0
    gsi = sum(GSI_WEIGHTS[k] * v for k, v in parts.items()) / wsum_g
    frame["GSI_z"] = (gsi - gsi.mean()) / (gsi.std() or 1.0)
    # common sample: participants scorable on every block
    need = ["Performance_z", "Volume_z", "Bout-to-bout_z", "Organization_z", "MI_z",
            *[f"{k}_z" for k in DOMAINS if k in dom_present], "GSI_z"]
    frame = frame[frame[need].notna().all(axis=1)].copy()
    return frame, list(SEASON_COLS) + ["wear_days_c"] + list(dev.columns)
