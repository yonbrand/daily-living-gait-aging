"""Rush Memory and Aging Project: the per-recording analysis table."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dlgait.columns import SEASON_COLS
from dlgait.config import Paths, load_paths

# Recordings whose bouts span more than this many days carry a mislabeled multi-
# deployment id; their median day-of-year is not a season, so their harmonics are NaN.
MAX_RECORDING_SPAN_DAYS = 60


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


def load_visits(paths: Paths | None = None, season: bool = True) -> pd.DataFrame:
    """One row per wrist recording: features, RADC covariates and outcomes."""
    paths = paths or load_paths()
    df = pd.read_csv(paths.map.visits, low_memory=False)
    return attach_season(df, paths) if season else df
