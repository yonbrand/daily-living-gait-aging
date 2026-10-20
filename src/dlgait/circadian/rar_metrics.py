"""Non-parametric rest-activity rhythm metrics, faithful to the published method.

This is the canonical RAR implementation. It supersedes both
`extraction.sleep_features.compute_rar_metrics` (which computes IS/IV at the wrong
epoch and whose L5/RA are dominated by ENMO rectification bias) and the interim
`extraction.rar_metrics_v2`.

The reference is nparACT (Blume C, Santhi N, Schabus M, MethodsX 2016), the package
the literature this project benchmarks against actually runs on -- specifically
Wallace DA, Johnson DA, Redline S, Sofer T, Kossowsky J, Sleep 2023;46(11):zsad220,
which is the NHANES 2011-2014 lifespan analysis.

nparACT splits the time resolution deliberately, and getting this wrong is what made
our numbers disagree with Wallace for IS and IV while L5/M10/RA replicated:

  IS, IV        HOURLY averaged activity. Blume states "xi are hourly values" under
                both formulas. At 1-minute resolution IV measures jitter inside
                active periods and carries no age association at all; at 1 hour it
                measures rest-to-activity transitions across the day and rises 26%
                between age 25 and 75. Same signal, opposite conclusion.
  L5, M10, RA   MINUTE-wise. "averages for ten and five hours are calculated on a
                minute-wise level across days ... across 24 h yielding a total of
                1440 values", i.e. a circular rolling window over the mean day
                profile with 1440 candidate positions.

Formulas, with the one correction that matters:

  IS = var(24 h profile) / var(all)   The n and p in Witting & Van Someren's written
       form cancel exactly. Carrying them, as sleep_features does, multiplies IS by
       the number of recording days: it then exceeds 1 and correlates +0.23 with
       wear_days in NHANES, +0.25 in RUSH, so a longer recording scores higher for
       nothing.
  IV = mean(squared successive difference) / var(all), over ADJACENT observed hours
       only. Compacting away unobserved hours would place the hours either side of a
       gap next to each other and score the jump as a real transition.
  RA = (M10 - L5) / (M10 + L5)

Input is a minute-level ACTIVITY series, expected to be MIMS. The metrics are
scale-free ratios except L5 and M10, which carry the input's units, so feeding ENMO
here would reproduce the rectification problem this module exists to avoid.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

MIN_ELAPSED_HOURS = 48       # a rhythm needs >= 2 days to be estimated at all
MIN_OBSERVED_HOURS = 24
MIN_PROFILE_MINUTES = 60 * 24 * 2


def compute_rar(activity_minute: pd.Series) -> Dict[str, float]:
    """IS / IV / L5 / M10 / RA / L5 onset from a minute-indexed activity Series.

    `activity_minute` must have a DatetimeIndex on real clock time; hour-of-day and
    minute-of-day are read from it, so a series indexed by position would silently
    produce a meaningless day profile. NaN marks an unusable minute (non-wear or
    missing) and is excluded rather than treated as zero activity.
    """
    out = {k: np.nan for k in ("rar_is", "rar_iv", "rar_l5", "rar_m10",
                               "rar_ra", "rar_l5_onset_hour",
                               "n_minutes", "n_hours_observed", "n_days_spanned")}
    s = activity_minute.dropna()
    out["n_minutes"] = int(len(s))
    if len(s) < MIN_PROFILE_MINUTES:
        return out
    idx, x = s.index, s.to_numpy(float)

    # ---- hourly grid on contiguous clock hours, NaN where unobserved
    h0 = idx[0].floor("h")
    hour_of_rec = ((idx - h0).total_seconds().to_numpy() // 3600).astype(int)
    n_hours = int(hour_of_rec.max()) + 1
    hsum = np.bincount(hour_of_rec, weights=x, minlength=n_hours)
    hcnt = np.bincount(hour_of_rec, minlength=n_hours)
    hourly = np.where(hcnt > 0, hsum / np.maximum(hcnt, 1), np.nan)
    obs = np.isfinite(hourly)
    out["n_hours_observed"] = int(obs.sum())
    out["n_days_spanned"] = float(n_hours / 24.0)

    if n_hours >= MIN_ELAPSED_HOURS and obs.sum() >= MIN_OBSERVED_HOURS:
        vals = hourly[obs]
        var_all = float(np.mean((vals - vals.mean()) ** 2))
        if var_all > 0:
            hod = (h0.hour + np.arange(n_hours)) % 24
            prof = np.array([hourly[obs & (hod == h)].mean() if (obs & (hod == h)).any()
                             else np.nan for h in range(24)])
            prof = prof[np.isfinite(prof)]
            if prof.size:
                out["rar_is"] = float(np.mean((prof - prof.mean()) ** 2) / var_all)
            pair = obs[:-1] & obs[1:]
            if pair.any():
                out["rar_iv"] = float(np.mean(np.diff(hourly)[pair] ** 2) / var_all)

    # ---- minute-wise mean day profile for L5 / M10 / RA
    mod = (idx.hour * 60 + idx.minute).to_numpy()
    msum = np.bincount(mod, weights=x, minlength=1440)
    mcnt = np.bincount(mod, minlength=1440)
    if not (mcnt > 0).any():
        return out
    prof_min = np.where(mcnt > 0, msum / np.maximum(mcnt, 1), np.nan)
    # Unobserved minutes take the profile mean so the rolling window stays defined;
    # with >= 2 days of data these are few, and leaving them NaN would propagate
    # through every window that touches them.
    prof_min = np.where(np.isfinite(prof_min), prof_min,
                        np.nanmean(prof_min))

    ext = np.concatenate([prof_min, prof_min])
    c = np.concatenate([[0.0], np.cumsum(ext)])
    roll = lambda w: (c[w:w + 1440] - c[:1440]) / w
    r5, r10 = roll(300), roll(600)
    l5_start = int(np.argmin(r5))
    l5, m10 = float(r5[l5_start]), float(r10.max())
    out["rar_l5"], out["rar_m10"] = l5, m10
    out["rar_l5_onset_hour"] = l5_start / 60.0
    if (m10 + l5) > 0:
        out["rar_ra"] = (m10 - l5) / (m10 + l5)
    return out
