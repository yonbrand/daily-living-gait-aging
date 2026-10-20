"""NHANES onset ages in men and women (Supplementary Table 12, last three columns):
cluster bootstrap on the full frame split by sex, 2,000 resamples, Holm over ten blocks.

    python -m analyses.nhanes_breakpoint_sex
"""
from __future__ import annotations

import warnings

from dlgait.config import load_paths
from dlgait.nhanes_analyses.onset import breakpoint_by_sex, lifespan_scores

N_BOOT, SEED = 2000, 0


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "nhanes_decline_onset"
    out.mkdir(parents=True, exist_ok=True)
    res = breakpoint_by_sex(lifespan_scores(paths), paths, n_boot=N_BOOT, seed=SEED)
    res.to_csv(out / "breakpoint_sex.csv", index=False)
    print(f"[out] {out / 'breakpoint_sex.csv'}")
    return res


if __name__ == "__main__":
    main()
