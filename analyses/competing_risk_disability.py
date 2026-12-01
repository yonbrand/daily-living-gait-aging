"""Competing-risk sensitivity for the 3-year incident mobility disability predictions.

The clinical-utility models (analyses.clinical_utility) are cause-specific Cox models in
which death before disability is censored, so 1 - S(3 y) estimates disability risk in
the absence of death. Here the same out-of-fold risks (same seeds, 20 repeats of
five-fold CV, every score fit inside the training folds) are scored against the observed
cumulative incidence with death as a competing event:

  * observed 3-y risk: 1 - Kaplan-Meier (death censored) and Aalen-Johansen (death
    competing);
  * observed/expected with each observed risk;
  * IPCW Brier score and IPA for cause 1 with competing events (deaths before the
    horizon are non-cases with weight 1/G(T-)), null model = Aalen-Johansen CIF.

Death counts as the competing event when the participant was censored for disability
and died within GRACE years of the last evaluation; otherwise the participant stays
censored at the last evaluation.

    python -m analyses.competing_risk_disability [--repeats 20] [--workers 10]
Writes results/competing_risk_disability/{metrics,repeats}.csv.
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
from lifelines import AalenJohansenFitter, KaplanMeierFitter  # noqa: E402

from analyses.clinical_utility import samples_by_comparator  # noqa: E402
from dlgait.clinic import comparison as C  # noqa: E402
from dlgait.clinic import survival as sv  # noqa: E402
from dlgait.clinic import utility as U  # noqa: E402
from dlgait.columns import AGE_COL, ID_COL  # noqa: E402
from dlgait.config import load_paths  # noqa: E402

KEY = "mobility_disability_binary"
GRACE = 1.5  # years between last evaluation and death for death to count as competing


def competing_status(s, df):
    """(time, status) with status 0 censored, 1 disability, 2 death before disability."""
    g = df.sort_values([ID_COL, AGE_COL]).groupby(ID_COL)
    first_age = g[AGE_COL].first().reindex(s.index)
    death_t = (g[sv.DEATH_COL].max().reindex(s.index) - first_age).astype(float)
    t = s["_time"].astype(float).copy()
    st = s["_event"].astype(int).copy()
    comp = (st == 0) & death_t.notna() & (death_t >= t) & (death_t <= t + GRACE)
    t[comp] = death_t[comp]
    st[comp] = 2
    return t.values, st.values


def aj_cif(t, st, h):
    ajf = AalenJohansenFitter(calculate_variance=False, jitter_level=1e-6, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ajf.fit(t, st, event_of_interest=1)
    cif = ajf.cumulative_density_
    return float(cif[cif.index <= h].iloc[-1, 0]) if (cif.index <= h).any() else 0.0


def km_risk(t, e, h):
    return 1.0 - float(KaplanMeierFitter().fit(t, e).survival_function_at_times(h).iloc[0])


def brier_cr(t, st, r, h, r0):
    """IPCW Brier for cause 1 with competing events, and IPA against risk r0."""
    gkm = KaplanMeierFitter().fit(t, (st == 0).astype(int))

    def G(x):
        return np.clip(gkm.survival_function_at_times(x).values, 1e-3, None)

    case = (t <= h) & (st == 1)
    other = (t <= h) & (st == 2)
    alive = t > h
    w = np.zeros(len(t))
    w[case] = 1.0 / G(t[case] - 1e-9)
    w[other] = 1.0 / G(t[other] - 1e-9)
    w[alive] = 1.0 / G(np.full(alive.sum(), h))
    y = case.astype(float)
    b = float(np.mean(w * (y - r) ** 2))
    b0 = float(np.mean(w * (y - r0) ** 2))
    return b, 1.0 - b / b0


def score(t, st, risk, h):
    e = (st == 1).astype(int)
    obs_km, obs_aj = km_risk(t, e, h), aj_cif(t, st, h)
    row = {}
    for j, m in enumerate(U.MODELS):
        r = risk[:, j]
        row[f"{m}_mean_risk"] = float(np.mean(r))
        row[f"{m}_oe_km"] = obs_km / float(np.mean(r))
        row[f"{m}_oe_aj"] = obs_aj / float(np.mean(r))
        row[f"{m}_ipa_km"] = U.brier_ipa(t, e, r, h)[1]
        row[f"{m}_brier_cr"], row[f"{m}_ipa_cr"] = brier_cr(t, st, r, h, obs_aj)
    for a, b, _ in U.CONTRASTS:
        for met in ("ipa_km", "ipa_cr"):
            row[f"d_{met}_{a}_{b}"] = row[f"{a}_{met}"] - row[f"{b}_{met}"]
    return row


def main(paths=None, repeats=U.REPEATS, workers=10):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    res = paths.results / "competing_risk_disability"
    res.mkdir(parents=True, exist_ok=True)
    df, _, _ = C.load_cohort(paths)
    samples, feat, levels = samples_by_comparator(paths)
    h = U.HORIZON[KEY]
    covs = list(sv.COV)
    reps, summ = [], []
    for comp in U.COMPARATORS:
        s = samples[(KEY, comp)]
        t, st = competing_status(s, df)
        risks = Parallel(n_jobs=workers)(
            delayed(U.cv_once)(s, feat, levels, comp, h, U.SEED + 1000 + r, covs)
            for r in range(repeats))
        rows = [{"comparator": comp, "repeat": r, **score(t, st, rk, h)}
                for r, rk in enumerate(risks)]
        reps += rows
        mean = pd.DataFrame(rows).drop(columns=["comparator", "repeat"]).mean()
        e = (st == 1).astype(int)
        summ.append({"comparator": comp, "n": len(s), "events": int(e.sum()),
                     "deaths_competing": int((st == 2).sum()),
                     "deaths_competing_by_h": int(((st == 2) & (t <= h)).sum()),
                     "obs_risk_km": km_risk(t, e, h), "obs_risk_aj": aj_cif(t, st, h),
                     **mean.to_dict()})
        print(f"[{comp}] n={len(s)} events={int(e.sum())} "
              f"competing={int((st == 2).sum())} KM {summ[-1]['obs_risk_km']:.3f} "
              f"AJ {summ[-1]['obs_risk_aj']:.3f} O/E M3 km {mean['M3_oe_km']:.2f} "
              f"aj {mean['M3_oe_aj']:.2f}", flush=True)
    pd.DataFrame(reps).to_csv(res / "repeats.csv", index=False)
    pd.DataFrame(summ).to_csv(res / "metrics.csv", index=False)
    print(f"[out] {res}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=U.REPEATS)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    main(repeats=a.repeats, workers=a.workers)
