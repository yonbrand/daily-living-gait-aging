"""Build demo/nhanes_demo.csv: a small sample of the NHANES analytic cohort for `run.py demo`.

NHANES 2011-2014 is public-use data; this file holds, for 200 randomly drawn participants
aged 20-79 (seed 2026), only the columns the facet and physical-activity scores read, plus
SEQN, age, sex, education and valid wear days. Maintainer tool: needs the NHANES build of
DATA.md (paths.nhanes.summary and labels).

    python tools/make_nhanes_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from dlgait.cohorts.nhanes import COVARS, load_nhanes  # noqa: E402
from dlgait.columns import AGE_COL, ID_COL  # noqa: E402
from dlgait.facets import CORE4, DOMAIN_DEFS, L1_METRICS, L2_FAMILIES, L3_METRICS, L4_METRICS  # noqa: E402

N, SEED, MAX_AGE = 200, 2026, 79
OUT = REPO / "demo" / "nhanes_demo.csv"


def feature_columns():
    cols = [f"bout_{m}_{s}" for s in ("median", "p10", "p90") for m in L1_METRICS]
    cols += [f"{f}_median" for f in L2_FAMILIES]
    cols += [f"var_var_{m}_median" for m in L3_METRICS]
    cols += [f"bout_{m}_cv" for m in L4_METRICS]
    for m in CORE4:
        cols += [f"dist_{m}_dip_stat", f"dist_{m}_shannon_entropy",
                 f"dist_{m}_wasserstein_to_normal", f"stability_{m}_mean_wasserstein"]
    cols += [f"bout_{m}_{s}" for m in CORE4 for s in ("l_skewness", "l_kurtosis")]
    cols += DOMAIN_DEFS["PA"]["cols"]
    return list(dict.fromkeys(cols))


def main():
    nh = load_nhanes(min_age=20)
    nh = nh[nh[AGE_COL] <= MAX_AGE]
    feats = feature_columns()
    missing = [c for c in feats if c not in nh.columns]
    if missing:
        raise SystemExit(f"columns absent from the NHANES summary: {missing}")
    keep = [ID_COL, AGE_COL, *COVARS, *feats]
    demo = nh.sample(n=N, random_state=SEED)[keep].sort_values(ID_COL)
    demo = demo.rename(columns={ID_COL: "seqn"})
    OUT.parent.mkdir(exist_ok=True)
    demo.to_csv(OUT, index=False, float_format="%.10g", lineterminator="\n")
    print(f"wrote {OUT} ({len(demo)} participants, {len(keep)} columns)")


if __name__ == "__main__":
    main()
