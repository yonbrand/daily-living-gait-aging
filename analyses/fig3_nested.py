"""Figure 3 and Supplementary Table 7, fully nested: the four-model clinic gait speed /
DLGI ladder for mortality and the three incident outcomes, with the facet scores, DLGI
weights and standardization re-estimated inside every training fold.

  Sample    participants with a baseline wrist recording AND a baseline clinic walk,
            one row per participant, on the reported-measure sample of Table 2.
  Models    Cox: M0 = age, sex, education, recording season, valid wear days, device;
            M1 + clinic gait speed; M2 + DLGI; M3 + both.
  Scoring   dlgait.clinic.utility.fit_scorer / apply_scorer on the training
            participants only.
  Metric    Harrell's c of the pooled out-of-fold linear predictor, averaged over 20
            repeats of stratified five-fold CV.
  CIs       500 participant bootstrap replicates, each rerunning the whole pipeline
            (one CV repeat, duplicates kept in one fold); percentile 95% CI and a
            two-sided bootstrap p = 2 * min(P(d* <= 0), P(d* >= 0)). Checkpointed in
            boot.csv, resumes where it stopped.

Writes results/fig3_nested/{metrics,boot}.csv.

    python -m analyses.fig3_nested [--boot 500] [--repeats 20] [--workers 12]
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
from lifelines import CoxPHFitter  # noqa: E402
from lifelines.utils import concordance_index  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from dlgait.clinic import comparison as C  # noqa: E402
from dlgait.clinic import survival as sv  # noqa: E402
from dlgait.clinic import utility as U  # noqa: E402
from dlgait.config import load_paths  # noqa: E402

OUTCOMES = ["mortality", "parkinsonism_yn", "mobility_disability_binary",
            "cognitive_impairment"]
MODELS = {"M0": [], "M1": ["g8_z"], "M2": ["gi_z"], "M3": ["g8_z", "gi_z"]}
CONTRASTS = {"gi_beyond_clinic": ("M3", "M1"), "clinic_beyond_gi": ("M3", "M2"),
             "clinic_vs_base": ("M1", "M0"), "gi_vs_base": ("M2", "M0")}
BOOT_TAG = "v1"
SEED = 20261126
MIN_BOOT_EVENTS = 25
BOOT_COLS = ([f"{m}_c" for m in MODELS] + [f"d_{k}" for k in CONTRASTS]
             + ["ok", "err", "b", "outcome", "tag"])


def build(paths):
    """(samples, feat, levels, covs): per-outcome frames with a baseline clinic walk."""
    df, long8, _ = C.load_cohort(paths)
    feat, levels = U.baseline_features(df)
    full, od = C.outcome_samples(df, long8, paths, matched=True)
    covs = list(sv.COV) + list(od.wrist_extra)
    samples = {}
    for key in OUTCOMES:
        s = full[key]
        miss = int(s[covs].isna().any(axis=1).sum())
        if miss:
            raise RuntimeError(f"{key}: {miss} rows missing a covariate")
        samples[key] = s
        print(f"[sample] {key}: n={len(s)} events={int(s['_event'].sum())}", flush=True)
    return samples, feat, levels, covs


def cv_lp(s, feat, levels, covs, seed, groups=None):
    """Pooled out-of-fold Cox linear predictor (n x 4 models)."""
    n = len(s)
    groups = np.arange(n) if groups is None else groups
    lp = np.full((n, len(MODELS)), np.nan)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    pid = s.index.values
    for tr, te in skf.split(np.zeros(n), s["_event"].values, groups):
        sc = U.fit_scorer(feat.loc[np.unique(pid[tr])], levels)
        x_tr = U.apply_scorer(sc, feat.loc[pid[tr]]).set_index(np.arange(len(tr)))
        x_te = U.apply_scorer(sc, feat.loc[pid[te]]).set_index(np.arange(len(te)))
        d_tr = s.iloc[tr][["_time", "_event"] + covs].reset_index(drop=True)
        d_te = s.iloc[te][covs].reset_index(drop=True)
        for j, terms in enumerate(MODELS.values()):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cph = CoxPHFitter().fit(pd.concat([d_tr, x_tr[terms]], axis=1),
                                        duration_col="_time", event_col="_event")
            lp[te, j] = np.asarray(cph.predict_log_partial_hazard(
                pd.concat([d_te, x_te[terms]], axis=1)), dtype=float).ravel()
    if not np.isfinite(lp).all():
        raise RuntimeError("non-finite out-of-fold linear predictor")
    return lp


def c_row(s, lp):
    t, e = s["_time"].values.astype(float), s["_event"].values.astype(int)
    row = {f"{m}_c": concordance_index(t, -lp[:, j], e) for j, m in enumerate(MODELS)}
    for k, (a, b) in CONTRASTS.items():
        row[f"d_{k}"] = row[f"{a}_c"] - row[f"{b}_c"]
    return row


def boot_one(b, s, feat, levels, covs):
    rng = np.random.default_rng(SEED + 7919 * b)
    while True:                                   # need events in every fold
        ix = rng.integers(0, len(s), len(s))
        if s["_event"].values[ix].sum() >= MIN_BOOT_EVENTS:
            break
    sb = s.iloc[ix]
    try:
        out = c_row(sb, cv_lp(sb, feat, levels, covs, SEED + b, groups=ix))
        out["ok"] = 1
    except Exception as ex:                       # noqa: BLE001 - recorded, not fatal
        out = {"ok": 0, "err": f"{type(ex).__name__}: {ex}"[:200]}
    out["b"] = b
    return out


def bootstrap(key, s, feat, levels, covs, B, workers, path):
    tag = f"{BOOT_TAG}|cov={'+'.join(covs)}"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if path.exists() and list(done.columns) != BOOT_COLS:
        raise SystemExit(f"{path}: header is not the fixed schema; delete it and rerun")
    if len(done):
        done = done[(done["outcome"] == key) & (done["tag"] == tag)]
    have = set(done["b"].astype(int)) if len(done) else set()
    todo = [b for b in range(B) if b not in have]
    print(f"[boot] {key}: {len(have)} on disk, {len(todo)} to run", flush=True)
    chunk = max(workers * 2, 24)
    for i in range(0, len(todo), chunk):
        res = Parallel(n_jobs=workers)(delayed(boot_one)(b, s, feat, levels, covs)
                                       for b in todo[i:i + chunk])
        out = pd.DataFrame(res)
        out["outcome"], out["tag"] = key, tag
        out = out.reindex(columns=BOOT_COLS)
        out.to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"    {key}: {min(i + chunk, len(todo))}/{len(todo)}", flush=True)
    allb = pd.read_csv(path)
    allb = allb[(allb["outcome"] == key) & (allb["tag"] == tag)]
    allb = allb.drop_duplicates("b", keep="last")
    return allb[(allb["ok"] == 1) & (allb["b"] < B)]


def main(paths=None, boot=500, repeats=20, workers=12):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    res = paths.results / "fig3_nested"
    res.mkdir(parents=True, exist_ok=True)
    samples, feat, levels, covs = build(paths)
    rows = []
    for key, s in samples.items():
        lps = Parallel(n_jobs=workers)(
            delayed(cv_lp)(s, feat, levels, covs, SEED + 1000 + r) for r in range(repeats))
        mean = pd.DataFrame([c_row(s, lp) for lp in lps]).mean()
        bt = bootstrap(key, s, feat, levels, covs, boot, workers, res / "boot.csv")
        row = {"outcome": key, "n": len(s), "events": int(s["_event"].sum()),
               "repeats": repeats, "boot_ok": len(bt),
               **{f"{m}_c": mean[f"{m}_c"] for m in MODELS}}
        for k in CONTRASTS:
            v = bt[f"d_{k}"].dropna()
            row[f"d_{k}"] = mean[f"d_{k}"]
            row[f"{k}_lo"], row[f"{k}_hi"] = v.quantile([0.025, 0.975])
            row[f"{k}_p"] = max(float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))),
                                1.0 / (len(v) + 1))
        rows.append(row)
        print(f"[{key}] c M0 {row['M0_c']:.3f} M1 {row['M1_c']:.3f} M2 {row['M2_c']:.3f} "
              f"M3 {row['M3_c']:.3f} | DLGI>clinic {row['d_gi_beyond_clinic']:+.3f}",
              flush=True)
    pd.DataFrame(rows).to_csv(res / "metrics.csv", index=False)
    print(f"[out] {res / 'metrics.csv'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    main(boot=a.boot, repeats=a.repeats, workers=a.workers)
