"""Supplementary Table 8: reciprocal incremental Cox models for the DLGI and clinic gait
speed (full covariate set: c columns are cv_adj_* / delta_c_meas)."""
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
CONTRASTS = [("MI_beyond_G8", "DLGI added to clinic gait speed"),
             ("G8_beyond_MI", "Clinic gait speed added to DLGI")]


def main(paths=None):
    paths = paths or load_paths()
    d = pd.read_csv(paths.results / "clinic_comparison" / "clinic_incremental.csv")
    rows = [["Outcome (n/events)", "Comparison", "HR per SD (95% CI)", "LR P",
             "Cross-validated c", "Δc (95% CI)"]]
    for key, lab in OUTCOMES:
        for con, what in CONTRASTS:
            r = d[(d.outcome == key) & (d.contrast == con)].iloc[0]
            rows.append([f"{lab} ({int(r.n)}/{int(r.events)})", what,
                         est_ci(r.HR, r.ci_lo, r.ci_hi, 2), fmt_p(r.lr_p),
                         f"{r.cv_adj_cov_c_index:.3f} to {r.cv_adj_c_index:.3f}",
                         est_ci(r.delta_c_meas, r.dcm_lo, r.dcm_hi, 3)])
    write_table(rows, paths.tables / "TableS8.csv")


if __name__ == "__main__":
    main()
