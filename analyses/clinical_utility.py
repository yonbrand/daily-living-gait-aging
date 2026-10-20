"""Clinical utility of the DLGI against clinic gait speed, total daily physical activity,
gait quantity and daily step count, for mortality (5 y) and incident mobility
disability (3 y). Clinic gait speed uses the matched cohort; the wrist comparators use
every participant with the activity inputs.

    python -m analyses.clinical_utility [--boot 500] [--repeats 20] [--workers 12]
Writes results/clinical_utility/{metrics,contrasts,boot}.csv. The bootstrap is
checkpointed in boot.csv and resumes where it stopped.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from dlgait.clinic import comparison as C  # noqa: E402
from dlgait.clinic import survival as sv  # noqa: E402
from dlgait.clinic import utility as U  # noqa: E402
from dlgait.config import load_paths  # noqa: E402


def samples_by_comparator(paths):
    """{(outcome, comparator): frame} and the baseline feature table."""
    df, long8, _ = C.load_cohort(paths)
    feat, levels = U.baseline_features(df)
    full, _ = C.outcome_samples(df, long8, paths, matched=False)
    out = {}
    for key in U.HORIZON:
        s = full[key]
        out[(key, "clinic")] = s[s["pc_G8_raw"].notna()].copy()
        bad = (feat.loc[s.index, ["raw_" + c for c in U.PA_COLS]].isna().all(axis=1)
               | feat.loc[s.index, "raw_" + U.STEP_COL].isna())
        act = s[~bad.values].copy()
        for comp in ("pa", "gq", "steps"):
            out[(key, comp)] = act
    return out, feat, levels


def main(paths=None, boot=U.BOOT, repeats=U.REPEATS, workers=12):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    res = paths.results / "clinical_utility"
    res.mkdir(parents=True, exist_ok=True)
    samples, feat, levels = samples_by_comparator(paths)
    covs = list(sv.COV)
    metrics, contrasts = [], []
    for key in U.HORIZON:
        h = U.HORIZON[key]
        for comp in U.COMPARATORS:
            s = samples[(key, comp)]
            prim = U.point_estimates(s, feat, levels, comp, h, covs, repeats, workers)
            metrics.append({"outcome": key, "comparator": comp, "horizon": h, "n": len(s),
                            "events": int(s["_event"].sum()), "repeats": repeats, **prim})
            print(f"[{key}/{comp}] n={len(s)} c M1 {prim['M1_c']:.3f} "
                  f"M3 {prim['M3_c']:.3f}", flush=True)
            bt = U.bootstrap(key, comp, s, feat, levels, h, covs, boot, workers,
                             res / "boot.csv")
            contrasts += U.contrast_rows(key, comp, h, prim, bt)
    pd.DataFrame(metrics).to_csv(res / "metrics.csv", index=False)
    pd.DataFrame(contrasts).to_csv(res / "contrasts.csv", index=False)
    print(f"[out] {res}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=U.BOOT)
    ap.add_argument("--repeats", type=int, default=U.REPEATS)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    main(boot=a.boot, repeats=a.repeats, workers=a.workers)
