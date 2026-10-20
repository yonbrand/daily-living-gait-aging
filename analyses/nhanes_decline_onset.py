"""NHANES decline onset per block (Fig. 4, Supplementary Fig. 11, Supplementary Table 12).

Writes results/nhanes_decline_onset/level_age_trajectory.csv.

    python -m analyses.nhanes_decline_onset
"""
from __future__ import annotations

import warnings

from dlgait.config import load_paths
from dlgait.nhanes_analyses.onset import decline_onsets, lifespan_scores

N_BOOT, SEED = 1000, 0


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "nhanes_decline_onset"
    out.mkdir(parents=True, exist_ok=True)
    table, _ = decline_onsets(lifespan_scores(paths), paths, n_boot=N_BOOT, seed=SEED)
    table.to_csv(out / "level_age_trajectory.csv", index=False)
    print(f"[out] {out / 'level_age_trajectory.csv'}")
    return table


if __name__ == "__main__":
    main()
