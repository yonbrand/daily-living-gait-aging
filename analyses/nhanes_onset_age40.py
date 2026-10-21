"""NHANES decline onset per block without adults under 40 (sensitivity for the primary
onsets in analyses.nhanes_decline_onset): the same broken-stick models, scores and
survey weights, fitted on ages 40-79 only.

Writes results/nhanes_onset_age40/level_age_trajectory.csv.

    python -m analyses.nhanes_onset_age40
"""
from __future__ import annotations

import warnings

from dlgait.config import load_paths
from dlgait.nhanes_analyses.onset import decline_onsets, lifespan_scores

N_BOOT, SEED, MIN_AGE = 1000, 0, 40


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "nhanes_onset_age40"
    out.mkdir(parents=True, exist_ok=True)
    table, _ = decline_onsets(lifespan_scores(paths), paths, n_boot=N_BOOT, seed=SEED,
                              min_age=MIN_AGE)
    table.to_csv(out / "level_age_trajectory.csv", index=False)
    print(f"[out] {out / 'level_age_trajectory.csv'}")
    return table


if __name__ == "__main__":
    main()
