"""Pairwise differences between NHANES onset ages (Supplementary Table 10): paired
cluster bootstrap, 2,000 resamples, Holm over the 45 pairs.

    python -m analyses.nhanes_breakpoint_diff
"""
from __future__ import annotations

import warnings

from dlgait.config import load_paths
from dlgait.nhanes_analyses.onset import breakpoint_differences, lifespan_scores

N_BOOT, SEED = 2000, 0


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "nhanes_decline_onset"
    out.mkdir(parents=True, exist_ok=True)
    res = breakpoint_differences(lifespan_scores(paths), paths, n_boot=N_BOOT, seed=SEED)
    res.to_csv(out / "breakpoint_diff.csv", index=False)
    print(f"[out] {out / 'breakpoint_diff.csv'}")
    return res


if __name__ == "__main__":
    main()
