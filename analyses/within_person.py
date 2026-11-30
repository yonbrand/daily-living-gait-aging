"""MAP descriptive structure and within-person aging (group A).

Writes results/within_person/:
  slopes.csv                 within-person slope of the ten measures, common sample
  change_in_rate.csv         quadratic within-person term per measure
  mutual_adjustment.csv      facet slopes adjusted for the other four facets
  slopes_2plus.csv           slopes refit on participants with 2+ recordings
  exemplar_slopes.csv        slope of each measure's fastest-declining metric
  slope_correlates.csv       per-person slope vs age, clinic walk, sex, education
  age_sex_correlations.csv   Spearman age / sex / delta-rho, MAP and NHANES
  correlations_map.csv, correlations_nhanes[_65].csv, correlation_summary.csv
  facet_variance.csv, facet_loadings.csv, domain_variance.csv, level_congruence.csv
  xsec_curves.csv           Extended Data Fig. 5 curves (NHANES 65-79, scored on 65+)
  xsec_slope_rank.csv       facet age slopes per cohort and their Spearman rho
  nhanes_exemplars.csv, nhanes_exemplar_curves.csv

    python -m analyses.within_person [step ...]
"""
from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd

from dlgait import within_person as W
from dlgait.cohorts import nhanes as NH
from dlgait.columns import AGE_COL, ID_COL, WEAR_COL
from dlgait.config import load_paths
from dlgait.facets import FACETS


def _out(paths):
    d = paths.results / "within_person"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_slopes(paths):
    full = W.score_map(W.load_map(paths))
    common = W.common_sample(full)
    out = _out(paths)
    W.slope_rows(common).to_csv(out / "slopes.csv", index=False)
    ids = common.groupby(ID_COL).size()
    two = common[common[ID_COL].isin(ids[ids >= 2].index)].copy()
    W.slope_rows(two).to_csv(out / "slopes_2plus.csv", index=False)
    W.exemplar_slopes(common).to_csv(out / "exemplar_slopes.csv", index=False)


def run_change_in_rate(paths):
    full = W.score_map(W.load_map(paths))
    common = W.common_sample(full)
    rows = []
    for k in W.MEASURES:
        r = W.change_in_rate(common, f"pc_{k}")
        if r is None:
            raise RuntimeError(f"{k}: change-in-rate model did not fit")
        rows.append({"measure": k, **r})
    pd.DataFrame(rows).to_csv(_out(paths) / "change_in_rate.csv", index=False)
    # scores fitted on the full frame, slopes on the common sample (the 649 with two or
    # more scorable recordings)
    corr, n = W.slope_correlates(common)
    corr.to_csv(_out(paths) / "slope_correlates.csv", index=False)
    print(f"[correlates] participants with a slope: {n}")


def run_mutual_adjustment(paths):
    df = W.load_map(paths)
    W.add_facet_scores(df)
    W.mutual_adjustment(df).to_csv(_out(paths) / "mutual_adjustment.csv", index=False)


def run_structure(paths):
    out = _out(paths)
    full = W.score_map(W.load_map(paths))
    a, n_a, _ = W.age_sex_map(full)
    b, n_b, _ = W.age_sex_nhanes(paths)
    pd.concat([a, b]).to_csv(out / "age_sex_correlations.csv", index=False)
    print(f"[age-sex] MAP n={n_a}  NHANES n={n_b}")

    Ca, load_a, n_a = W.correlation_matrix(W.load_map(paths))
    nh = NH.load_nhanes(paths, min_age=W.NHANES_MIN_AGE, verbose=False)
    nh = nh[nh[AGE_COL] <= W.NHANES_MAX_AGE].reset_index(drop=True)
    Cb, _, n_b = W.correlation_matrix(nh, ref_load=load_a, nhanes=True)
    Ca.to_csv(out / "correlations_map.csv")
    Cb.to_csv(out / "correlations_nhanes.csv")
    print(f"[correlations] MAP n={n_a}  NHANES n={n_b}")
    # NHANES aged 65 and over (top-coded 80 kept), quoted in the text and caption only
    nh65 = NH.load_nhanes(paths, min_age=65, verbose=False)
    Cc, _, n_c = W.correlation_matrix(nh65, ref_load=load_a, nhanes=True)
    Cc.to_csv(out / "correlations_nhanes_65.csv")
    summ = []
    for cohort, C, n in (("MAP", Ca, n_a), ("NHANES 20-79", Cb, n_b),
                         ("NHANES 65+", Cc, n_c)):
        f = C.loc[FACETS, FACETS].values
        pairs = f[np.triu_indices(len(FACETS), 1)]
        cross = C.loc[["PA"], FACETS].values.ravel()
        summ.append({"cohort": cohort, "n": n, "facet_mean": pairs.mean(),
                     "facet_min": pairs.min(), "facet_max": pairs.max(),
                     "facet_nongait_mean": cross.mean()})
    pd.DataFrame(summ).to_csv(out / "correlation_summary.csv", index=False)

    var, load = W.facet_variance(W.load_map(paths))
    var.to_csv(out / "facet_variance.csv", index=False)
    load.to_csv(out / "facet_loadings.csv", index=False)
    ru = W.domain_variance(W.load_map(paths))
    nhd = W.domain_variance(NH.load_nhanes(paths, min_age=W.NHANES_MIN_AGE, verbose=False))
    pd.DataFrame([{"domain": k, "n_features": v[0], "pc1_var_rush": v[1],
                   "pc1_var_nhanes": nhd.get(k, (None, None))[1]}
                  for k, v in ru.items()]).to_csv(out / "domain_variance.csv", index=False)
    base = W.load_map(paths).dropna(subset=[WEAR_COL])
    base = base.sort_values(AGE_COL).groupby(ID_COL, sort=False).head(1).reset_index(drop=True)
    W.nhanes_congruence(paths, base).to_csv(out / "level_congruence.csv", index=False)


def run_xsec(paths):
    out = _out(paths)
    ru, nh_scores, nh = W.xsec_scores(paths, W.load_map(paths))
    _, nh65, _ = W.xsec_scores(paths, W.load_map(paths), nhanes_min_age=W.XSEC_NHANES_MIN_AGE)
    print(f"[xsec] MAP n={len(ru)}  NHANES 20-79 n={len(nh_scores)}  NHANES 65-79 n={len(nh65)}")
    W.xsec_curves(ru, nh65).to_csv(out / "xsec_curves.csv", index=False)
    rank, rho = W.xsec_slope_rank(ru, nh65)
    rank.assign(spearman_rho=rho).to_csv(out / "xsec_slope_rank.csv", index=False)
    print(f"[xsec] facet slope ranking NHANES 65-79 vs MAP: Spearman rho {rho:.2f}")
    sel, curves = W.nhanes_exemplars(nh, nh_scores)
    sel.to_csv(out / "nhanes_exemplars.csv", index=False)
    curves.to_csv(out / "nhanes_exemplar_curves.csv", index=False)


STEPS = {"slopes": run_slopes, "change_in_rate": run_change_in_rate,
         "mutual_adjustment": run_mutual_adjustment, "structure": run_structure,
         "xsec": run_xsec}


def main(paths=None, steps=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    for name in steps or STEPS:
        t0 = time.time()
        STEPS[name](paths)
        print(f"[{name}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(steps=sys.argv[1:] or None)
