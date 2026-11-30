"""Counts for the participant flow diagram (Extended Data Figure 1), computed from the
MAP table with each analysis's inclusion rule:

  cohort          participants with a recording and complete id, age, sex, education
                  and device
  within-person   recordings scored on every reported measure (five facets, DLGI,
                  physical activity; the common sample of the aging models); 'modelled'
                  additionally requires the season harmonics
  cross-sectional each participant's first recording, scored on every reported measure
  clinic          first recording with a clinic 8-ft walk, scored on every reported
                  measure (the clinic correlation sample)
  mortality       positive follow-up from the first recording and complete on every
                  baseline score, the covariates and the recording covariates
  incident        outcome-free at the evaluation coinciding with the first recording,
                  with follow-up, complete as for mortality (confirmed-onset rule)
  super movers    first visit at age >= 80 with a clinic walk, free of dementia;
                  'scorable' = with a visit from then on complete on every score

    python -m analyses.participant_flow
Writes results/participant_flow/counts.csv (one row per box line).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from dlgait import supermovers as S  # noqa: E402
from dlgait.clinic import comparison as C  # noqa: E402
from dlgait.clinic import survival as sv  # noqa: E402
from dlgait.columns import AGE_COL, ID_COL, SEASON_COLS  # noqa: E402
from dlgait.config import load_paths  # noqa: E402
from dlgait.facets import REPORTED  # noqa: E402

# printed in the manuscript's figure (gait_facets_29_11b; hard-coded there); compared,
# never used
PRINTED = {"cohort_participants": 1023, "cohort_recordings": 2523,
           "wp_excluded": 12, "wp_participants": 1011, "wp_recordings": 2492,
           "wp_modelled": 2491, "wp_2plus": 649, "wp_3plus": 384,
           "xs_excluded": 14, "xs_participants": 1009,
           "clinic_no_walk": 75, "clinic_not_scorable": 3, "clinic_participants": 945,
           "mort_no_followup": 82, "mort_not_scorable": 13, "mort_participants": 928,
           "mort_deaths": 304, "mort_mean_followup": 4.5,
           "parkinsonism_yn_n": 430, "parkinsonism_yn_events": 196,
           "mobility_disability_binary_n": 503, "mobility_disability_binary_events": 234,
           "cognitive_impairment_n": 628, "cognitive_impairment_events": 157,
           "sm_participants": 711, "sm_super": 41, "sm_scorable": 710}


def counts(paths):
    df, long8, base8 = C.load_cohort(paths)
    c = {"cohort_participants": df[ID_COL].nunique(), "cohort_recordings": len(df)}
    rep_cols = [f"pc_{k}" for k in REPORTED]

    scored = df.dropna(subset=[f"pc_{k}" for k in REPORTED])
    nrec = scored.groupby(ID_COL).size()
    c.update({"wp_participants": scored[ID_COL].nunique(), "wp_recordings": len(scored),
              "wp_modelled": len(scored.dropna(subset=SEASON_COLS)),
              "wp_2plus": int((nrec >= 2).sum()), "wp_3plus": int((nrec >= 3).sum())})
    c["wp_excluded"] = c["cohort_participants"] - c["wp_participants"]

    first = df.sort_values(AGE_COL).groupby(ID_COL).head(1)
    c["xs_participants"] = int(first[rep_cols].notna().all(axis=1).sum())
    c["xs_excluded"] = c["cohort_participants"] - c["xs_participants"]

    n8 = int(base8[rep_cols].notna().all(axis=1).sum())
    c.update({"clinic_no_walk": c["cohort_participants"] - len(base8),
              "clinic_not_scorable": len(base8) - n8, "clinic_participants": n8})

    full, od = C.outcome_samples(df, long8, paths, matched=False)
    surv = sv.mortality_survival(od.df, od.panel_path)
    m = full["mortality"]
    c.update({"mort_no_followup": c["cohort_participants"] - len(surv),
              "mort_not_scorable": len(surv) - len(m), "mort_participants": len(m),
              "mort_deaths": int(m["_event"].sum()),
              "mort_mean_followup": round(float(m["_time"].mean()), 1)})
    for oc in sv.INCIDENT_OUTCOMES:
        c[f"{oc}_n"] = len(full[oc])
        c[f"{oc}_events"] = int(full[oc]["_event"].sum())

    sdf, score_cols = S.build_scores(df.copy())
    idx = S.assign_phenotype(S.eligible_index(sdf))
    # scorable = a qualifying-or-later visit complete on every score (compare_slopes)
    post = S.post_index_visits(sdf, idx)
    post = post[post[list(score_cols.values())].notna().all(axis=1)]
    c.update({"sm_participants": len(idx), "sm_super": int(idx["super"].sum()),
              "sm_scorable": int(post[ID_COL].nunique())})
    return c


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "participant_flow"
    out.mkdir(parents=True, exist_ok=True)
    c = counts(paths)
    t = pd.DataFrame([{"count": k, "value": v, "printed": PRINTED.get(k)}
                      for k, v in c.items()])
    t["matches_print"] = t["value"] == t["printed"]
    t.to_csv(out / "counts.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
