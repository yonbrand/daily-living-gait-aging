"""The DLGI against the five facet scores and against flexible models fed every
daily-living gait feature, mortality (5 y) and incident mobility disability (3 y), on
the clinic-matched cohort.

    python -m analyses.full_feature_benchmark [--boot 200] [--repeats 5] [--workers 12]
Writes results/full_feature_benchmark/{metrics,contrasts,params,boot}.csv. The bootstrap
(about 3.5 h on 12 workers) is checkpointed in boot.csv and resumes where it stopped.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from dlgait.clinic import benchmark as FB  # noqa: E402
from dlgait.clinic import comparison as C  # noqa: E402
from dlgait.clinic import survival as sv  # noqa: E402
from dlgait.clinic import utility as U  # noqa: E402
from dlgait.config import load_paths  # noqa: E402

PRIMARY = ["C", "D"]      # the Holm family: vs A, both outcomes


def main(paths=None, boot=FB.BOOT, repeats=FB.REPEATS, workers=12):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    res = paths.results / "full_feature_benchmark"
    res.mkdir(parents=True, exist_ok=True)
    df, long8, _ = C.load_cohort(paths)
    feat, levels = U.baseline_features(df)
    feat, ml_cols = FB.gait_features(df, feat)
    samples, _ = C.outcome_samples(df, long8, paths)
    covs = list(sv.COV)
    metrics, contrasts, params = [], [], []
    for key, h in U.HORIZON.items():
        s = samples[key]
        out = Parallel(n_jobs=min(repeats, workers))(
            delayed(FB.cv_once)(s, feat, levels, ml_cols, h, FB.SEED + 1000 + r, covs)
            for r in range(repeats))
        mean = pd.DataFrame([FB.summarize(s, r, h) for r, _ in out]).mean().to_dict()
        for _, p in out:
            params += [{"outcome": key, **q} for q in p]
        metrics.append({"outcome": key, "horizon": h, "n": len(s),
                        "events": int(s["_event"].sum()), "repeats": repeats,
                        "n_gait_features": len(ml_cols), **mean})
        print(f"[{key}] c " + " ".join(f"{m} {mean[f'{m}_c']:.3f}" for m in FB.MODELS),
              flush=True)
        bt = FB.bootstrap(key, s, feat, levels, ml_cols, h, covs, boot, workers,
                          res / "boot.csv")
        for m in FB.MODELS[1:]:
            for met in FB.D_METRICS:
                col = f"d_{met}_{m}_A"
                v = bt[col].dropna()
                contrasts.append({
                    "outcome": key, "model": m, "metric": met,
                    "reference": mean[f"A_{met}"], "value": mean[f"{m}_{met}"],
                    "delta": mean[col], "lo": float(v.quantile(0.025)),
                    "hi": float(v.quantile(0.975)),
                    "p_boot": float(max(1.0 / len(v), min(1.0, 2 * min(
                        (v <= 0).mean(), (v >= 0).mean())))),
                    "boot_ok": int(len(v))})
        for m in FB.MODELS:
            for met in ["cslope", "oe"]:
                v = bt[f"{m}_{met}"].dropna()
                contrasts.append({"outcome": key, "model": m, "metric": met,
                                  "reference": np.nan, "value": mean[f"{m}_{met}"],
                                  "delta": np.nan, "lo": float(v.quantile(0.025)),
                                  "hi": float(v.quantile(0.975)), "p_boot": np.nan,
                                  "boot_ok": int(len(v))})
    con = pd.DataFrame(contrasts)
    prim = (con["metric"] == "c") & con["model"].isin(PRIMARY)
    con["p_holm"] = np.nan
    con.loc[prim, "p_holm"] = FB.holm(con.loc[prim, "p_boot"].values)
    pd.DataFrame(metrics).to_csv(res / "metrics.csv", index=False)
    con.to_csv(res / "contrasts.csv", index=False)
    pd.DataFrame(params).to_csv(res / "params.csv", index=False)
    print(f"[out] {res}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=FB.BOOT)
    ap.add_argument("--repeats", type=int, default=FB.REPEATS)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    main(boot=a.boot, repeats=a.repeats, workers=a.workers)
