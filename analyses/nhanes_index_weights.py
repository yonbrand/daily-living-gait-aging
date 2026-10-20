"""Derive the NHANES DLGI and GSI weights: PC1 loadings over the block scores on the
NHANES 20+ analytic cohort (N = 8,075; top-coded 80 bin included, the fit has no age
term), normalized to sum to 1. These are the NHANES_MI_WEIGHTS / NHANES_GSI_WEIGHTS
constants in dlgait.cohorts.nhanes. Writes results/nhanes_index_weights/weights.csv.

    python -m analyses.nhanes_index_weights
"""
from __future__ import annotations

import warnings

import pandas as pd

from dlgait.cohorts.nhanes import (attach_domain_scores, build_scores, load_nhanes,
                                   map_facet_loadings, resolve_facets)
from dlgait.config import load_paths
from dlgait.facets import DOMAINS, FACETS, pc1_loading_weights


def compute(paths=None):
    paths = paths or load_paths()
    nh = load_nhanes(paths, min_age=20)
    scores, _, _ = build_scores(nh, resolve_facets(nh, verbose=False),
                                ref_loadings=map_facet_loadings(paths))
    dom, present = attach_domain_scores(nh, verbose=False)
    for k in present:
        scores[k] = dom[f"pc_{k}"].values
    lv = {k: k for k in FACETS if k in scores.columns}
    w_dlgi, i_dlgi = pc1_loading_weights(scores, lv)
    gs = {**lv, **{k: k for k in DOMAINS if k in scores.columns}}
    w_gsi, i_gsi = pc1_loading_weights(scores, gs)
    return w_dlgi, i_dlgi, w_gsi, i_gsi


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    w_dlgi, i_dlgi, w_gsi, i_gsi = compute(paths)
    rows = ([{"index": "DLGI", "block": k, "weight": v, **i_dlgi} for k, v in w_dlgi.items()]
            + [{"index": "GSI", "block": k, "weight": v, **i_gsi} for k, v in w_gsi.items()])
    out = paths.results / "nhanes_index_weights"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "weights.csv", index=False)
    print(pd.DataFrame(rows))


if __name__ == "__main__":
    main()
