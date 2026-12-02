"""Supplementary Table 7: reciprocal incremental Cox models for the DLGI and clinic gait
speed. HR and LR P from results/clinic_comparison/clinic_incremental.csv (full covariate
set); the c columns are the fully nested Figure 3 ladder (results/fig3_nested), facet
scores and DLGI weights refit in every training fold; the Δc P is its bootstrap P."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd  # noqa: E402

from dlgait.clinic.fmt import est_ci, fmt_p, write_table  # noqa: E402
from dlgait.config import load_paths  # noqa: E402

OUTCOMES = [("mortality", "All-cause mortality"),
            ("mobility_disability_binary", "Incident mobility disability"),
            ("parkinsonism_yn", "Incident parkinsonism"),
            ("cognitive_impairment", "Incident cognitive impairment")]
# (contrast, label, nested model without -> with, nested contrast)
CONTRASTS = [("MI_beyond_G8", "DLGI added to clinic gait speed", "M1", "gi_beyond_clinic"),
             ("G8_beyond_MI", "Clinic gait speed added to DLGI", "M2", "clinic_beyond_gi")]


def main(paths=None):
    paths = paths or load_paths()
    d = pd.read_csv(paths.results / "clinic_comparison" / "clinic_incremental.csv")
    nest = pd.read_csv(paths.results / "fig3_nested" / "metrics.csv").set_index("outcome")
    rows = [["Outcome (n/events)", "Comparison", "HR per SD (95% CI)", "LR P",
             "Cross-validated c", "Δc (95% CI)", "Δc P"]]
    for key, lab in OUTCOMES:
        nr = nest.loc[key]
        for con, what, without, nk in CONTRASTS:
            r = d[(d.outcome == key) & (d.contrast == con)].iloc[0]
            if (int(nr["n"]), int(nr["events"])) != (int(r.n), int(r.events)):
                raise RuntimeError(f"{key}: nested and incremental samples differ")
            rows.append([f"{lab} ({int(r.n)}/{int(r.events)})", what,
                         est_ci(r.HR, r.ci_lo, r.ci_hi, 2), fmt_p(r.lr_p),
                         f"{nr[without + '_c']:.3f} to {nr['M3_c']:.3f}",
                         est_ci(nr[f"d_{nk}"], nr[f"{nk}_lo"], nr[f"{nk}_hi"], 3),
                         fmt_p(nr[f"{nk}_p"])])
    write_table(rows, paths.tables / "TableS7.csv")


if __name__ == "__main__":
    main()
