"""Hazard ratios by follow-up period (Supplementary Table 19).

Each Table 2 gait model (the five facets and the DLGI) is refit on the Table 2 sample
and scores: for mortality the first-recording scores of analyses.map_mortality, for the
incident outcomes the common samples of prepare_base. It is refit with the measure's coefficient free to differ between three
follow-up periods cut at the tertiles of the outcome's event times; covariates keep
one coefficient. Fit as (start, stop] episodes with lifelines' CoxTimeVaryingFitter.
Equality of the three period HRs: likelihood-ratio test against the single-HR model
(2 df), BH within outcome.

Writes results/ph_timesplit/ph_timesplit_cox.csv.

    python -m analyses.ph_timesplit
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, CoxTimeVaryingFitter
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

from analyses import map_mortality
from analyses.incremental_ladder import samples
from analyses.map_incident import load_cohort
from dlgait.config import load_paths
from dlgait.outcomes.scores import COV, MORT_Z, PREDICTORS, prepare_base, raw_col

KEYS = ["MI", "L1", "L2", "L3", "L4", "L5"]
N_PERIODS = 3
LABEL = {"mortality": "All-cause mortality", "parkinsonism_yn": "Incident parkinsonism",
         "mobility_disability_binary": "Incident mobility disability",
         "cognitive_impairment": "Incident cognitive impairment"}


def cuts(fixed):
    t = fixed.loc[fixed["_event"] == 1, "_time"].to_numpy()
    c = np.quantile(t, np.linspace(0, 1, N_PERIODS + 1)[1:-1])
    if len(np.unique(c)) < N_PERIODS - 1:
        raise RuntimeError(f"degenerate cut points {c}")
    return [float(x) for x in c]


def episodes(sub, cut):
    edges = [0.0, *cut, np.inf]
    out = []
    for p in range(N_PERIODS):
        lo, hi = edges[p], edges[p + 1]
        e = sub[sub["_time"] > lo].copy()
        e["start"] = lo
        e["stop"] = np.minimum(e["_time"], hi)
        e["_event"] = np.where(e["_time"] <= hi, e["_event"], 0)
        e["period"] = p
        out.append(e)
    ep = pd.concat(out)
    ep = ep[ep["stop"] > ep["start"]]
    ep["_id"] = ep.index
    return ep.reset_index(drop=True)


def fit_key(fixed, raw, cut, wrist_extra, demog=COV, standardize=True):
    """standardize=False keeps `raw` on its own scale (already a z-score, as the
    Table 2 mortality scores are)."""
    cov = list(demog) + list(wrist_extra)
    sub = fixed[["_time", "_event", raw] + cov].dropna().copy()
    if standardize:
        sd = sub[raw].std()
        sub["x"] = (sub[raw] - sub[raw].mean()) / (sd if sd and np.isfinite(sd) else 1.0)
    else:
        sub["x"] = sub[raw]
    sub = sub.drop(columns=[raw])
    ep = episodes(sub, cut)
    per = [f"x_p{p}" for p in range(N_PERIODS)]
    for p, c in enumerate(per):
        ep[c] = ep["x"] * (ep["period"] == p)
    base_cols = ["_id", "start", "stop", "_event"] + cov
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = CoxTimeVaryingFitter().fit(ep[base_cols + per], id_col="_id",
                                          event_col="_event", start_col="start",
                                          stop_col="stop")
        red = CoxTimeVaryingFitter().fit(ep[base_cols + ["x"]], id_col="_id",
                                         event_col="_event", start_col="start",
                                         stop_col="stop")
        ref = CoxPHFitter().fit(sub[["_time", "_event", "x"] + cov],
                                duration_col="_time", event_col="_event")
    if not np.isclose(red.params_["x"], ref.params_["x"], atol=1e-4):
        raise RuntimeError("episode split does not reproduce the Cox fit")
    row = {"HR_overall": float(np.exp(ref.params_["x"])),
           "p_equal": float(chi2.sf(2 * (full.log_likelihood_ - red.log_likelihood_),
                                    df=N_PERIODS - 1)),
           "n": int(len(sub)), "events": int(sub["_event"].sum())}
    s = full.summary
    edges = [0.0, *cut, float(sub["_time"].max())]
    for p, c in enumerate(per):
        row[f"HR_p{p}"] = float(np.exp(s.loc[c, "coef"]))
        row[f"lo_p{p}"] = float(np.exp(s.loc[c, "coef lower 95%"]))
        row[f"hi_p{p}"] = float(np.exp(s.loc[c, "coef upper 95%"]))
        row[f"events_p{p}"] = int(ep.loc[ep["period"] == p, "_event"].sum())
        row[f"years_p{p}"] = f"{edges[p]:.1f}-{edges[p + 1]:.1f}"
    return row


def run(paths):
    df = load_cohort(paths)
    pb = prepare_base(df, paths)
    rows = []
    frame, extra = map_mortality.build(paths)
    mort = frame.rename(columns={"followup": "_time", "died": "_event"})
    need = ["_time", "_event", *[MORT_Z[k] for k in KEYS], *map_mortality.DEMOG, *extra]
    mort = mort[need].dropna()
    cut = cuts(mort)
    for key in KEYS:
        rows.append({"outcome": LABEL["mortality"], "key": key,
                     **fit_key(mort, MORT_Z[key], cut, extra, map_mortality.DEMOG,
                               standardize=False)})
    for oc, fixed in samples(pb, df, paths):
        if oc == "mortality":
            continue
        cut = cuts(fixed)
        for key, _, _ in PREDICTORS:
            if key in KEYS:
                rows.append({"outcome": LABEL[oc], "key": key,
                             **fit_key(fixed, raw_col(key), cut, pb.wrist_extra)})
    out = pd.DataFrame(rows)
    out["q_equal"] = np.nan
    for _, g in out.groupby("outcome"):
        out.loc[g.index, "q_equal"] = multipletests(g["p_equal"], method="fdr_bh")[1]
    return out


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    res = run(paths)
    out = paths.results / "ph_timesplit"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "ph_timesplit_cox.csv", index=False)
    print(f"[out] {out / 'ph_timesplit_cox.csv'}")


if __name__ == "__main__":
    main()
