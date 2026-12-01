"""Rush Memory and Aging Project: the per-recording analysis table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dlgait.columns import SEASON_COLS
from dlgait.config import Paths, load_paths

# Recordings whose bouts span more than this many days carry a mislabeled multi-
# deployment id; their median day-of-year is not a season, so their harmonics are NaN.
MAX_RECORDING_SPAN_DAYS = 60

# A recording whose visit label is impossible is dropped. Its implied RADC baseline
# (recording date minus fu_year) plus the participant's last evaluated fu_year must not
# fall after the follow-up data freeze by more than the tolerance; a label that is too
# low (for example the same file filed as visit 0 and visit 11) fails this check.
RADC_FOLLOWUP_FREEZE = pd.Timestamp("2026-08-04")
LABEL_TOLERANCE_YEARS = 1.0
# A RADC visit row counts as an evaluation only if one of these is recorded; trailing
# rows with none of them are placeholders for visits not yet held.
CLINICAL_VISIT_COLS = ["dcfdx", "cogn_global", "rosbsum", "katzsum", "iadlsum",
                       "parksc", "motor10", "gait_speed"]


def recording_season(bouts: pd.DataFrame) -> pd.DataFrame:
    """Annual and semiannual harmonics of each recording's median bout date.
    `bouts` has columns subject_id (recording id) and start_time."""
    b = bouts[["subject_id", "start_time"]].copy()
    b["start_time"] = pd.to_datetime(b["start_time"], errors="coerce")
    b = b.dropna(subset=["start_time"])
    g = b.groupby("subject_id")["start_time"]
    rec = pd.DataFrame({"rec_med": g.median(),
                        "span_days": (g.max() - g.min()).dt.days}).reset_index()
    rec = rec.rename(columns={"subject_id": "sub_id"})
    doy = rec["rec_med"].dt.dayofyear.astype(float)
    doy[(rec["span_days"] > MAX_RECORDING_SPAN_DAYS).values] = np.nan
    ang = 2 * np.pi * doy / 365.25
    rec["season_doy"] = doy
    rec["season_sin1"], rec["season_cos1"] = np.sin(ang), np.cos(ang)
    rec["season_sin2"], rec["season_cos2"] = np.sin(2 * ang), np.cos(2 * ang)
    return rec[["sub_id", "season_doy"] + SEASON_COLS]


def attach_season(df: pd.DataFrame, paths: Paths) -> pd.DataFrame:
    """Merge the season harmonics onto the visit table by recording id (sub_id)."""
    rec = pd.read_csv(paths.map.recording_season)
    missing = set(df["sub_id"].dropna()) - set(rec["sub_id"])
    if missing:
        raise RuntimeError(f"recording_season lacks {len(missing)} recordings; "
                           "rebuild it with `python run.py extract-map`")
    return df.merge(rec[["sub_id"] + SEASON_COLS], on="sub_id", how="left")


def evaluated_visits(long: pd.DataFrame) -> pd.DataFrame:
    """Rows of the RADC long table that hold at least one clinical measurement."""
    cols = [c for c in CLINICAL_VISIT_COLS if c in long.columns]
    if not cols:
        raise RuntimeError("RADC long table has none of CLINICAL_VISIT_COLS")
    return long[long[cols].notna().any(axis=1)]


_DATES_CACHE: dict = {}


def recording_dates(paths: Paths) -> pd.Series:
    """Median bout timestamp of each recording, indexed by sub_id (cached per file)."""
    key = str(paths.map.features_dir)
    if key in _DATES_CACHE:
        return _DATES_CACHE[key]
    b = pd.read_csv(paths.map.features_dir / "tables" / "all_bouts.csv",
                    usecols=["subject_id", "start_time"])
    b["start_time"] = pd.to_datetime(b["start_time"], errors="coerce")
    _DATES_CACHE[key] = b.dropna(subset=["start_time"]).groupby("subject_id")[
        "start_time"].median()
    return _DATES_CACHE[key]


def mislabeled_recordings(df: pd.DataFrame, paths: Paths) -> pd.Index:
    """sub_ids whose fu_year label is impossible given the recording date and the
    participant's last evaluated RADC visit (see RADC_FOLLOWUP_FREEZE)."""
    long = pd.read_excel(paths.map.radc_long_followup, usecols=lambda c: c in
                         ["projid", "fu_year", *CLINICAL_VISIT_COLS])
    last_fu = evaluated_visits(long).groupby("projid")["fu_year"].max()
    dates = df["sub_id"].map(recording_dates(paths))
    if dates.isna().any():
        raise RuntimeError(f"{int(dates.isna().sum())} recordings have no bout dates")
    baseline = dates - pd.to_timedelta(df["fu_year"] * 365.25, unit="D")
    last = df["projid"].map(last_fu)
    unchecked = baseline.isna() | last.isna()
    if unchecked.any():
        raise RuntimeError(f"{int(unchecked.sum())} recordings cannot be checked: no "
                           "fu_year or no evaluated RADC visit for the participant")
    implied_last = baseline + pd.to_timedelta(last * 365.25, unit="D")
    limit = RADC_FOLLOWUP_FREEZE + pd.Timedelta(days=365.25 * LABEL_TOLERANCE_YEARS)
    return pd.Index(df.loc[(implied_last > limit).to_numpy(), "sub_id"])


def load_visits(paths: Paths | None = None, season: bool = True) -> pd.DataFrame:
    """One row per wrist recording: features, RADC covariates and outcomes.
    Recordings with an impossible visit label (mislabeled_recordings) are dropped."""
    paths = paths or load_paths()
    df = pd.read_csv(paths.map.visits, low_memory=False)
    bad = mislabeled_recordings(df, paths)
    if len(bad):
        print(f"[map] dropping {len(bad)} recordings with impossible visit labels")
        df = df[~df["sub_id"].isin(bad)].reset_index(drop=True)
    return attach_season(df, paths) if season else df
