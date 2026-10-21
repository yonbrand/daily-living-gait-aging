"""Correlation of person-specific rates of decline, DLGI vs clinic gait speed, from a
bivariate mixed model with a 200-replicate parametric bootstrap CI (matched cohort).

    python -m analyses.clinic_bivariate
Writes results/clinic_bivariate/bivariate_slopes.csv. Needs R >= 4 with nlme and MASS
(Rscript from the RSCRIPT environment variable, else PATH).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from dlgait.clinic import bivariate as BV  # noqa: E402
from dlgait.clinic import comparison as C  # noqa: E402
from dlgait.columns import ID_COL  # noqa: E402
from dlgait.config import load_paths  # noqa: E402


def main(paths=None):
    paths = paths or load_paths()
    out = paths.results / "clinic_bivariate"
    out.mkdir(parents=True, exist_ok=True)
    _df, long8, base8 = C.load_cohort(paths)
    long_mi = BV.long_pair(long8, "MI")
    print(f"[matched] {base8[ID_COL].nunique()} participants; "
          f"{len(long_mi)} stacked clinic + DLGI rows")
    # participant-level input stays under results/ (gitignored) and is removed after
    with tempfile.TemporaryDirectory(dir=out) as td:
        in_csv = Path(td) / "bivariate_long.csv"
        long_mi.to_csv(in_csv, index=False)
        BV.run_r(in_csv, out / "bivariate_slopes.csv")
    res = pd.read_csv(out / "bivariate_slopes.csv")
    if not res["converged"].astype(bool).all():
        raise RuntimeError(f"bivariate model failed: {res['error'].tolist()}")
    print(res[["key", "slope_cor", "slope_cor_lo", "slope_cor_hi", "n_subj",
               "n_obs"]].round(3).to_string(index=False))
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
