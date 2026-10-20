"""Rest-activity rhythm metrics for NHANES from CDC's minute-level MIMS.

    python -m dlgait.cohorts.nhanes_build.circadian --summary <subject_features.csv>
        --labels <nhanes_labels.csv> --cache-dir <dir> --out <nhanes_circadian_rar.csv>

CDC publishes minute MIMS (PAXMTSM) and a wear prediction (PAXPREDM) for every
participant, so NHANES does not need MIMS recomputed from raw data; the metrics use
the same code as MAP (dlgait.circadian.rar_metrics.compute_rar). Source: the
PhysioNet republication on a SEQN x PAXDAYM x min_1..min_1440 grid (`download`).

Participants: the analytic sample of the summary (merged with the labels, age 20 to
80, i.e. including the top-coded 80, >= 3 wear days, complete sex, education and wear
days). Wear minutes are PAXPREDM 1 (wake wear) or 2 (sleep wear); a MIMS of -0.01
(not computable) is missing. A valid day has >= 16 h of wear and a participant needs
>= 4 valid days (Wallace et al., Sleep 2023). Days are placed at their PAXDAYM offset
on an arbitrary anchor date, so a missing day stays a 24 h hole; compute_rar uses
only the time of day and elapsed time.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dlgait.circadian.rar_metrics import compute_rar
from dlgait.cohorts.nhanes_build import MIN_AGE
from dlgait.cohorts.nhanes_build.download import PHYSIONET_FILES

MAX_AGE = 80
MIN_WEAR_DAYS = 3
WEAR_CODES = (1, 2)
VALID_DAY_WEAR_MIN = 16 * 60
MIN_VALID_DAYS = 4
ANCHOR = pd.Timestamp("2011-01-03")
MIN_COLS = [f"min_{i}" for i in range(1, 1441)]
COVARS = ["msex", "educ", "wear_days"]


def cohort(summary: Path, labels: Path) -> pd.DataFrame:
    """seqn, age_at_visit, msex, educ of the analytic sample, sorted by seqn."""
    df = pd.read_csv(summary, usecols=["projid", "wear_days"])
    lab = pd.read_csv(labels).rename(columns={"seqn": "projid"})
    df = df.merge(lab[["projid", "age_at_visit", "msex", "educ"]], on="projid",
                  how="inner")
    df = df[(df["age_at_visit"] >= MIN_AGE) & (df["wear_days"] >= MIN_WEAR_DAYS)]
    df = df.dropna(subset=COVARS)
    df = df[df["age_at_visit"] <= MAX_AGE]
    df = df.rename(columns={"projid": "seqn"})
    df["seqn"] = df["seqn"].astype(int)
    return df[["seqn", "age_at_visit", "msex", "educ"]]


def load_grid(path, keep) -> dict:
    """{seqn: {PAXDAYM: (1440,) array}} for the seqns in keep."""
    out = {}
    for chunk in pd.read_csv(path, usecols=["SEQN", "PAXDAYM"] + MIN_COLS,
                             chunksize=4000):
        chunk = chunk[chunk.SEQN.isin(keep)]
        if chunk.empty:
            continue
        vals = chunk[MIN_COLS].to_numpy(float)
        for i, (s, day) in enumerate(zip(chunk.SEQN.values, chunk.PAXDAYM.values)):
            out.setdefault(int(s), {})[int(day)] = vals[i]
    return out


def one_subject(seqn, mims_days, pred_days) -> dict:
    row = {"seqn": seqn}
    days = sorted(set(mims_days) & set(pred_days))
    if not days:
        row["status"] = "no overlapping PAXMTSM/PAXPREDM days"
        return row
    vals, idx = [], []
    for d in days:
        m = mims_days[d].astype(float).copy()
        m[m < 0] = np.nan
        m[~np.isin(pred_days[d], WEAR_CODES)] = np.nan
        vals.append(m)
        idx.append(ANCHOR + pd.Timedelta(days=d - 1)
                   + pd.to_timedelta(np.arange(1440), unit="m"))
    s = pd.Series(np.concatenate(vals), index=pd.DatetimeIndex(np.concatenate(idx)))

    per_day = s.notna().groupby(s.index.normalize()).sum()
    valid = per_day[per_day >= VALID_DAY_WEAR_MIN].index
    row["n_days_recorded"] = int(len(per_day))
    row["n_valid_days"] = int(len(valid))
    if len(valid) < MIN_VALID_DAYS:
        row["status"] = f"only {len(valid)} valid days (<{MIN_VALID_DAYS})"
        return row
    s = s[s.index.normalize().isin(valid)]
    row.update(compute_rar(s))
    row["mims_median"] = float(np.nanmedian(s.to_numpy()))
    row["status"] = "ok"
    return row


def run(summary: Path, labels: Path, cache_dir: Path) -> pd.DataFrame:
    nh = cohort(summary, labels)
    keep = set(nh.seqn)
    print(f"[circadian] analytic sample age {MIN_AGE}-{MAX_AGE}: {len(keep)}", flush=True)
    pred = load_grid(Path(cache_dir) / PHYSIONET_FILES["pred"], keep)
    mims = load_grid(Path(cache_dir) / PHYSIONET_FILES["mims"], keep)
    rows = []
    for seqn in sorted(keep):
        if seqn not in mims or seqn not in pred:
            rows.append({"seqn": seqn, "status": "no MIMS grid"})
        else:
            rows.append(one_subject(seqn, mims[seqn], pred[seqn]))
    return pd.DataFrame(rows).merge(nh, on="seqn", how="left")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", required=True, type=Path,
                    help="subject_features.csv from the first `build` call")
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--cache-dir", required=True, type=Path,
                    help="folder with the two PhysioNet files (`download`)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    d = run(a.summary, a.labels, a.cache_dir)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out, index=False)
    print(f"[circadian] {len(d)} participants, {int((d.status == 'ok').sum())} usable "
          f"-> {a.out}")
    print(d.status.value_counts().to_string())


if __name__ == "__main__":
    main()
