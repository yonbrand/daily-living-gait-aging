"""Incremental prognostic value of successive mobility measures (Supplementary Table 11).

Four nested Cox models per outcome on the outcome's common sample: demographics; plus
physical activity; plus gait quantity (F2); plus F1, F3, F4 and F5. A further contrast
re-enters the final model with F5 last. Every model carries age, sex, education,
season, wear days and device. Each step reports the HR of a single added term, the
likelihood-ratio test against the step before, and the cross-validated increment in c
(delta_c_meas, recording-adjusted). The final step's q is BH across the four outcomes.

Writes results/incremental_ladder/volume_anchor_incremental.csv.

    python -m analyses.incremental_ladder
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from analyses.map_incident import load_cohort
from dlgait.config import load_paths
from dlgait.outcomes.cox import increment
from dlgait.outcomes.scores import COV, prepare_base
from dlgait.outcomes.survival import INCIDENT_OUTCOMES, incident_sample, mortality_sample

OUTCOMES = ["mortality", *INCIDENT_OUTCOMES]
FINAL = "PUBSET_beyond_PA_L2"
# (contrast, anchor blocks, added blocks)
CONTRASTS = [("PA_alone", [], ["PA"]),
             ("L2_beyond_PA", ["PA"], ["L2"]),
             (FINAL, ["PA", "L2"], ["L1", "L3", "L4", "L5"]),
             ("L5_beyond_all", ["PA", "L2", "L1", "L3", "L4"], ["L5"])]


def samples(pb, df, paths):
    yield "mortality", mortality_sample(pb, df, paths.map.radc_long_followup)
    for oc in INCIDENT_OUTCOMES:
        yield oc, incident_sample(pb, df, oc)[0]


def run(paths, df=None, pb=None):
    df = load_cohort(paths) if df is None else df
    pb = prepare_base(df, paths) if pb is None else pb
    rows = []
    for oc, fixed in samples(pb, df, paths):
        print(f"  [{oc}] {len(fixed)} at risk, {int(fixed['_event'].sum())} events")
        for key, anchor, add in CONTRASTS:
            r = increment(fixed, anchor, add, COV, pb.wrist_extra)
            if r is not None:
                rows.append({"outcome": oc, "contrast": key, **r})
    res = pd.DataFrame(rows)
    m = res["contrast"] == FINAL
    for src, dst in (("lr_p", "q_lr_fig"), ("dc_p", "q_dc_fig"), ("dcm_p", "q_dcm_fig")):
        res[dst] = np.nan
        ok = m & res[src].notna()
        res.loc[ok, dst] = multipletests(res.loc[ok, src], method="fdr_bh")[1]
    return res


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    res = run(paths)
    out = paths.results / "incremental_ladder"
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "volume_anchor_incremental.csv", index=False)
    print(f"[out] {out / 'volume_anchor_incremental.csv'}")


if __name__ == "__main__":
    main()
