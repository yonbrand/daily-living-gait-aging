"""Daily-living gait against clinic gait speed: baseline correlations, within-person
aging slopes and reciprocal incremental Cox models on the matched cohort.

    python -m analyses.clinic_comparison
Writes results/clinic_comparison/{clinic_corr,clinic_slopes,clinic_incremental}.csv.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dlgait.clinic import comparison as C  # noqa: E402
from dlgait.config import load_paths  # noqa: E402


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "clinic_comparison"
    out.mkdir(parents=True, exist_ok=True)
    df, long8, base8 = C.load_cohort(paths)
    print(f"[matched] {len(base8)} participants, {len(long8)} clinic-walk visits")
    C.correlations(base8).to_csv(out / "clinic_corr.csv", index=False)
    C.aging_slopes(long8).to_csv(out / "clinic_slopes.csv", index=False)
    samples, od = C.outcome_samples(df, long8, paths)
    for k, s in samples.items():
        print(f"[sample] {k}: {len(s)} at risk, {int(s['_event'].sum())} events")
    C.prognosis(samples, od.wrist_extra).to_csv(out / "clinic_incremental.csv", index=False)
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
