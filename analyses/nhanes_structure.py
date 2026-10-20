"""PC1 share of variance per block in MAP and NHANES and transfer of the MAP loadings
to NHANES (Supplementary Table 2). Writes to results/nhanes_structure/.

    python -m analyses.nhanes_structure
"""
from __future__ import annotations

import warnings

import pandas as pd

from dlgait.config import load_paths
from dlgait.nhanes_analyses import structure as S


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "nhanes_structure"
    out.mkdir(parents=True, exist_ok=True)
    S.facet_congruence(paths, min_age=65).to_csv(out / "level_congruence_65.csv", index=False)
    S.facet_congruence(paths, min_age=20).to_csv(out / "level_congruence_20.csv", index=False)
    S.nongait_congruence(paths).to_csv(out / "nongait_congruence.csv", index=False)
    pd.DataFrame([S.nongait_share_20plus(paths)]).to_csv(out / "nongait_share_20.csv",
                                                          index=False)
    pd.DataFrame([S.dlgi_row(paths)]).to_csv(out / "dlgi_variance.csv", index=False)
    S.facet_share_difference(paths).to_csv(out / "pcvar_facet_diff.csv", index=False)
    S.nongait_share_difference(paths).to_csv(out / "pcvar_nongait_diff.csv", index=False)
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
