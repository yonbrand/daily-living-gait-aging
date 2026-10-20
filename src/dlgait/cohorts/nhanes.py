"""NHANES 2011-2014: the cross-sectional analysis table and the facet scores.

NHANES has one wrist recording per participant, so every analysis here is
between-person. Facets are refit natively on NHANES (same feature definitions, own
PC1) and their signs aligned to the MAP loadings by Tucker's congruence.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dlgait.columns import AGE_COL, ID_COL, WEAR_COL
from dlgait.config import REPO, Paths, load_paths
from dlgait.facets import (GSI_WEIGHTS, attach_domain_scores, baseline_pc1,
                           resolve_facets, weighted_index)

LABEL_COVARS = ["msex", "educ"]          # from nhanes_labels.csv
COVARS = [*LABEL_COVARS, WEAR_COL]       # wear_days comes from the subject summary
KEYS = ["L1", "L2", "L3", "L4", "L5", "MI"]
MIN_AGE = 65
MIN_WEAR_DAYS = 3

# Frozen DLGI and GSI weights: PC1 loadings over the block scores on the NHANES analytic
# cohort (age >= 20, >= 3 valid wear days, complete covariates; N = 8,075, 7,477 complete
# on all eight blocks), fit once so every NHANES analysis reports the same index.
NHANES_MI_WEIGHTS = {"L1": 0.2324188927817225, "L2": 0.1723706700556267,
                     "L3": 0.12788153590071252, "L4": 0.22014393169486693,
                     "L5": 0.2471849695670715}
NHANES_GSI_WEIGHTS = {"L1": 0.1566573194476674, "L2": 0.1314700965110491,
                      "L3": 0.058598475179763916, "L4": 0.1281362092977335,
                      "L5": 0.16227396493602936, "PA": 0.15386936955298197,
                      "SLEEP": 0.12311263252777202, "CIRC": 0.08588193254700284}


def load_nhanes(paths: Paths | None = None, min_age=MIN_AGE, min_wear=MIN_WEAR_DAYS,
                verbose=True):
    """One row per participant: subject summary merged with age, sex and education,
    restricted to age >= min_age, wear days >= min_wear and complete covariates.
    The participant id (seqn) is renamed to ID_COL."""
    paths = paths or load_paths()
    df = pd.read_csv(paths.nhanes.summary)
    lab = pd.read_csv(paths.nhanes.labels).rename(columns={"seqn": ID_COL})
    df = df.merge(lab[[ID_COL, AGE_COL, *LABEL_COVARS]], on=ID_COL, how="inner")
    n0 = len(df)
    df = df[df[AGE_COL] >= min_age]
    n1 = len(df)
    if WEAR_COL in df.columns and min_wear:
        df = df[df[WEAR_COL] >= min_wear]
    n2 = len(df)
    df = df.dropna(subset=[c for c in COVARS if c in df.columns])
    if verbose:
        print(f"[nhanes] merged {n0}; age>={min_age} {n1}; wear>={min_wear} {n2}; "
              f"complete covariates {len(df)}")
    return df.reset_index(drop=True)


def tucker_phi(load_a, load_b):
    """Tucker's congruence (cosine of two loading vectors) over the shared features.
    Returns (phi, n_shared, pearson_r); NaN with fewer than 3 shared features."""
    shared = [c for c in load_a if c in load_b]
    if len(shared) < 3:
        return np.nan, len(shared), np.nan
    x = np.array([load_a[c] for c in shared], float)
    y = np.array([load_b[c] for c in shared], float)
    denom = np.sqrt(np.sum(x ** 2)) * np.sqrt(np.sum(y ** 2))
    phi = float(np.dot(x, y) / denom) if denom else np.nan
    r = float(np.corrcoef(x, y)[0, 1]) if len(shared) > 2 else np.nan
    return phi, len(shared), r


def build_scores(df, facets, ref_loadings=None):
    """Unit-SD PC1 score per facet, plus "MI" = PC1 over the union of facet features.

    ref_loadings None (MAP, the reference): sign from baseline_pc1's clinic-walk anchor.
    ref_loadings given: each score is flipped so its loading vector has a positive
    Tucker phi with the reference. Returns (scores, loadings, pc1_var)."""
    groups = dict(facets)
    groups["MI"] = sum(facets.values(), [])
    scores, loadings, pc1_var = {}, {}, {}
    for key, cols in groups.items():
        s, var = baseline_pc1(df, cols, return_var=True)
        if s is None:
            continue
        load = var["loadings"]
        if ref_loadings is not None and key in ref_loadings:
            phi, _, _ = tucker_phi(load, ref_loadings[key])
            if np.isfinite(phi) and phi < 0:
                s = -s
                load = {c: -w for c, w in load.items()}
        sd = s.std()
        scores[key] = (s - s.mean()) / sd if sd else s * np.nan
        loadings[key] = load
        pc1_var[key] = var["pc1_var"]
    out = pd.DataFrame(scores)
    carry = [ID_COL, AGE_COL] + [c for c in COVARS if c in df.columns]
    out[carry] = df[carry].values
    return out, loadings, pc1_var


def reweight_mi(scores, weights=None):
    """Replace the union-PC1 "MI" column of a build_scores() frame with the DLGI: the
    weighted mean of the facet scores (default NHANES_MI_WEIGHTS), restandardized to
    unit SD. Absent facets drop out with the weights renormalized."""
    present = [k for k in ("L1", "L2", "L3", "L4", "L5")
               if k in scores.columns and scores[k].notna().any()]
    if not present:
        return scores
    if weights is None:
        weights = {k: NHANES_MI_WEIGHTS[k] for k in present if k in NHANES_MI_WEIGHTS}
    usable = [k for k in present if k in weights]
    wsum = sum(weights[k] for k in usable)
    if not usable or wsum == 0:
        return scores
    mi = sum(weights[k] * scores[k] for k in usable) / wsum
    sd = mi.std()
    mi = mi * np.nan if (not np.isfinite(sd) or sd == 0) else (mi - mi.mean()) / sd
    scores = scores.copy()
    scores["MI"] = mi
    return scores


def transport_scores(df, ref_loadings):
    """Apply reference (MAP) PC1 loadings to NHANES features, each feature standardized
    on the NHANES sample; rows with no observed feature are NaN. Unit-SD scores.
    Returns (scores, n_shared)."""
    scores, nshared = {}, {}
    for key in KEYS:
        load = ref_loadings.get(key)
        if not load:
            continue
        shared = [c for c in load if c in df.columns]
        if len(shared) < 3:
            continue
        Z = df[shared].replace([np.inf, -np.inf], np.nan).astype(float)
        empty = Z.isna().all(axis=1)
        mu, sd = Z.mean(), Z.std().replace(0, 1.0)
        Zz = ((Z - mu) / sd).fillna(0.0)
        w = np.array([load[c] for c in shared], float)
        s = pd.Series(Zz.values @ w, index=df.index).mask(empty)
        ssd = s.std()
        scores[key] = (s - s.mean()) / ssd if ssd else s * np.nan
        nshared[key] = len(shared)
    out = pd.DataFrame(scores)
    carry = [ID_COL, AGE_COL] + [c for c in COVARS if c in df.columns]
    out[carry] = df[carry].values
    return out, nshared


# --- MAP reference loadings -------------------------------------------------------
# The NHANES facet signs are aligned to the MAP baseline PC1 loadings. When the MAP
# table is not available they come from frozen/map_pc1_loadings.json (aggregate
# loadings only), written by analyses/nhanes_map_loadings.py.
FROZEN_MAP_LOADINGS = REPO / "frozen" / "map_pc1_loadings.json"


def load_map_baseline(paths: Paths | None = None, verbose=True):
    """MAP comparator: each participant's first recording, complete on age, sex,
    education and wear days (n = 1,023)."""
    paths = paths or load_paths()
    df = pd.read_csv(paths.map.visits, low_memory=False)
    df = df.dropna(subset=[ID_COL, AGE_COL, *COVARS])
    base = df.sort_values(AGE_COL).groupby(ID_COL, sort=False).head(1)
    base = base.reset_index(drop=True)
    if verbose:
        print(f"[map] baseline N={len(base)}")
    return base


def map_facet_loadings_from_data(paths: Paths | None = None):
    """MAP baseline PC1 loadings and PC1 shares for L1-L5 and the union "MI"."""
    base = load_map_baseline(paths, verbose=False)
    _, load, var = build_scores(base, resolve_facets(base, verbose=False))
    return load, var


def map_facet_loadings(paths: Paths | None = None):
    """MAP reference loadings: computed from the MAP table when it is present, else read
    from the frozen aggregate file."""
    paths = paths or load_paths()
    if Path(paths.map.visits).exists():
        return map_facet_loadings_from_data(paths)[0]
    with open(FROZEN_MAP_LOADINGS, encoding="utf-8") as f:
        return json.load(f)["loadings"]


# --- survey design ------------------------------------------------------------------
DEMO_FILES = ("DEMO_G", "DEMO_H")
AGE_BANDS = [20, 30, 40, 50, 60, 70, 80, 200]   # re-weight cells
MIN_CELL = 30                                   # retained participants per cell


def read_xpt(path):
    """A SAS XPORT file with SEQN as int."""
    df = pd.read_sas(path, format="xport")
    if "SEQN" in df.columns:
        df["SEQN"] = df["SEQN"].astype("int64")
    return df


def load_design(paths: Paths | None = None):
    """MEC weight (halved for two pooled cycles), stratum and PSU per seqn. Strata and
    PSUs are namespaced by cycle because their codes repeat across cycles."""
    paths = paths or load_paths()
    frames = []
    for i, code in enumerate(DEMO_FILES):
        d = read_xpt(Path(paths.nhanes.dir) / "_cache" / f"{code}.xpt")
        stra = pd.to_numeric(d["SDMVSTRA"], errors="coerce").astype("Int64").astype(str)
        psu = pd.to_numeric(d["SDMVPSU"], errors="coerce").astype("Int64").astype(str)
        frames.append(pd.DataFrame({
            "seqn": d["SEQN"].astype("int64"),
            "w": pd.to_numeric(d["WTMEC2YR"], errors="coerce") / float(len(DEMO_FILES)),
            "strata": f"c{i}_" + stra,
            "psu": f"c{i}_" + stra + "_" + psu,
            "cycle": code}))
    return pd.concat(frames, ignore_index=True).dropna(subset=["w"]).set_index("seqn")


def _default_demo(paths: Paths):
    lab = pd.read_csv(paths.nhanes.labels).rename(columns={"age_at_visit": "age"})
    if "ridreth3" not in lab.columns:
        lab["ridreth3"] = -1
    out = lab[["seqn", "age", "msex", "ridreth3"]].copy()
    out["seqn"] = out["seqn"].astype("int64")
    out["eth"] = pd.to_numeric(out["ridreth3"], errors="coerce")
    return (out.drop(columns=["ridreth3"]).set_index("seqn")
            .groupby(level=0).first())


def reweight_accel(design, analytic_seqn, paths: Paths | None = None):
    """Adjust the survey weights for the accelerometry and wear-time exclusions: within
    each age x sex x ethnicity cell the retained participants' weights are scaled so the
    cell recovers its weighted total before exclusions. Cells with fewer than MIN_CELL
    retained participants pool to age x sex, then age, then the global ratio.
    Returns w, w_raw, strata, psu, cycle indexed by seqn, restricted to analytic_seqn."""
    paths = paths or load_paths()
    keep = pd.Index(sorted(set(analytic_seqn)))
    d = design.join(_default_demo(paths), how="left")
    for c, fill in (("age", d["age"].median()), ("msex", -1), ("eth", -1)):
        d[c] = d[c].fillna(fill)
    b = pd.cut(d["age"], bins=AGE_BANDS, right=False,
               labels=False).astype("Int64").astype(str)
    sx = d["msex"].astype("Int64").astype(str)
    fine = b + "|" + sx + "|" + d["eth"].astype("Int64").astype(str)
    cells = (fine, b + "|" + sx, b)
    d["_in"] = d.index.isin(keep)
    ratios = {}
    gl_before, gl_after = d["w"].sum(), d.loc[d["_in"], "w"].sum()
    gl_ratio = gl_before / gl_after if gl_after > 0 else 1.0
    for key in cells:
        d["_cell"] = key
        before = d.groupby("_cell", observed=True)["w"].sum()
        sub = d[d["_in"]]
        after = sub.groupby("_cell", observed=True)["w"].sum()
        n_ret = sub.groupby("_cell", observed=True).size()
        for cell in before.index:
            if cell in ratios:
                continue
            if n_ret.get(cell, 0) >= MIN_CELL and after.get(cell, 0) > 0:
                ratios[cell] = float(before[cell] / after[cell])
    r = pd.Series(np.nan, index=d.index)
    for key in cells:
        r = r.fillna(key.map(ratios))
    r = r.fillna(gl_ratio)
    out = d.loc[keep.intersection(d.index)].copy()
    out["w_raw"] = out["w"]
    out["w"] = out["w"] * r.reindex(out.index).values
    return out[["w", "w_raw", "strata", "psu", "cycle"]]


def cluster_bootstrap_index(strata, psu, rng):
    """One design-based resample: PSUs drawn with replacement within each stratum
    (single-PSU strata carried through). Returns positional indices."""
    strata, psu = np.asarray(strata), np.asarray(psu)
    take = []
    for s in np.unique(strata):
        m = strata == s
        clusters = np.unique(psu[m])
        if len(clusters) < 2:
            take.append(np.flatnonzero(m))
            continue
        for c in rng.choice(clusters, size=len(clusters), replace=True):
            take.append(np.flatnonzero(m & (psu == c)))
    return np.concatenate(take) if take else np.arange(len(strata))


# --- the ten NHANES blocks ----------------------------------------------------------
def block_scores(nh, ref_loadings, verbose=False):
    """Facet scores L1-L5 (signs aligned to `ref_loadings`), the DLGI as "MI" (frozen
    NHANES weights, unit SD), the three non-gait measures and the GSI (frozen NHANES
    weights on the baseline-SD ruler). `nh` gains the l3cv_* columns in place."""
    scores, _, _ = build_scores(nh, resolve_facets(nh, verbose=verbose),
                                ref_loadings=ref_loadings)
    scores = reweight_mi(scores)
    dom, present = attach_domain_scores(nh, verbose=verbose)
    for k in present:
        scores[k] = dom[f"pc_{k}"].reindex(scores.index)
    blocks = {k: k for k in GSI_WEIGHTS if k in scores.columns}
    gsi = weighted_index(scores, blocks, {k: NHANES_GSI_WEIGHTS[k] for k in blocks})
    if gsi is not None:
        scores["GSI"] = gsi
    return scores
