"""Build the MAP analysis table from the extraction outputs and the RADC files.

    python -m dlgait.cohorts.build_map --features <dir> --circadian <circadian_rar.csv>
        --radc-long <long.xlsx> --radc-cross <cross.xlsx> --out <dir>

<features> holds one folder per extraction run (axivity/, axivity_2024new/,
geneactive/), each with bouts/, windows/, daily_pa/, daily_sleep/ and rar/.
axivity_2024new is the 2024 recruitment batch recorded with the same Axivity device;
it is folded into `axivity`. Writes:

  map_visits.csv        one row per recording with an RADC visit: features, RADC
                        variables, derived outcomes, MIMS rest-activity metrics
  recording_season.csv  season harmonics of each recording's median bout date
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dlgait.cohorts.map import recording_season
from dlgait.extraction.aggregate_subjects import (_preprocess_bout_df,
                                                  aggregate_from_directory)
from dlgait.extraction.io_utils import canonical_id

KEYS = ["projid", "fu_year"]
NEW_BATCH, DEVICE = "axivity_2024new", "axivity"
# Rest-activity metrics taken from the MIMS circadian run (dlgait.circadian); the
# ENMO-based values the extraction writes for these are replaced. rar_sri is kept.
RAR_COLS = ["rar_is", "rar_iv", "rar_l5", "rar_m10", "rar_ra", "rar_l5_onset_hour"]


def _int_keys(df):
    for k in KEYS:
        if k in df.columns:
            df[k] = pd.to_numeric(df[k], errors="raise").astype("int64")
    return df


def recording_features(features: Path) -> pd.DataFrame:
    """Per-recording summary over every extraction folder (folder order: sorted), the
    2024 batch relabelled, one row per (projid, fu_year) keeping the first."""
    ss = _int_keys(aggregate_from_directory(str(features), include_hist_bins=True))
    ss = ss.drop_duplicates(KEYS, keep="first")
    ss.loc[ss["device"] == NEW_BATCH, "device"] = DEVICE
    return ss


def all_bouts(features: Path) -> pd.DataFrame:
    """Every bout with its start time. A recording extracted in both Axivity folders
    keeps the 2024 batch."""
    parts = []
    for d in sorted(p for p in features.iterdir() if (p / "bouts").is_dir()):
        for f in sorted((d / "bouts").glob("*.csv")):
            try:
                b = pd.read_csv(f, usecols=lambda c: c in (
                    "subject_id", "start_time", "duration_sec", "pa_amplitude",
                    "bout_pa_mean"))
            except pd.errors.EmptyDataError:
                continue
            b = _preprocess_bout_df(b)
            b["device"] = d.name
            parts.append(b[["subject_id", "start_time", "device"]])
    df = pd.concat(parts, ignore_index=True)
    df["subject_id"] = df["subject_id"].astype(str)
    both = (set(df.loc[df["device"] == DEVICE, "subject_id"])
            & set(df.loc[df["device"] == NEW_BATCH, "subject_id"]))
    return df[~((df["device"] == DEVICE) & df["subject_id"].isin(both))]


def circadian(path: Path) -> pd.DataFrame:
    """MIMS rest-activity metrics, one row per recording: among successful runs, the
    file with the most valid days, ties broken by file name."""
    c = pd.read_csv(path)
    c = c[c["status"] == "ok"].sort_values(["canonical_id", "n_valid_days", "file"],
                                           ascending=[True, False, True])
    return c.drop_duplicates("canonical_id", keep="first").set_index("canonical_id")[RAR_COLS]


def derive_outcomes(df):
    """Binary outcomes and age at visit from the RADC variables."""
    m = df["rosbsum"]
    df["mobility_disability_binary"] = (m > 0).astype(float).where(m.notna())
    d = df["dcfdx"]
    df["cognitive_impairment"] = (d > 1).astype(float).where(d.notna())
    df["age_at_visit"] = df["age_bl"] + df["fu_year"]
    return df


def build(features: Path, circadian_csv: Path, radc_long: Path, radc_cross: Path):
    ss = recording_features(features)
    cross = _int_keys(pd.read_excel(radc_cross))
    long = _int_keys(pd.read_excel(radc_long))
    for d in (cross, long):
        if "study" in d.columns:
            d["study"] = d["study"].astype(str).str.strip()
    long = long.rename(columns={"falls_yn": "falls_binary"})
    assert cross["projid"].is_unique, "the cross-sectional file must have one row per projid"
    gc = ss.merge(long, on=KEYS, how="inner", validate="one_to_one", suffixes=("", "_long"))
    dup = [c for c in cross.columns if c in gc.columns and c != "projid"]
    gc = gc.merge(cross.drop(columns=dup), on="projid", how="left", validate="many_to_one")
    bad = [c for c in gc.columns if c.endswith(("_x", "_y", "_long"))]
    assert not bad, f"column collisions after the RADC merge: {bad}"
    gc = derive_outcomes(gc)

    rar = circadian(circadian_csv)
    cid = gc["sub_id"].map(canonical_id)
    for col in RAR_COLS:
        gc[col] = cid.map(rar[col])
    gc["circ_v2_matched"] = cid.isin(rar.index).astype("int64")

    season = recording_season(all_bouts(features))
    return gc, season


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--circadian", required=True, type=Path)
    ap.add_argument("--radc-long", required=True, type=Path)
    ap.add_argument("--radc-cross", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    visits, season = build(a.features, a.circadian, a.radc_long, a.radc_cross)
    a.out.mkdir(parents=True, exist_ok=True)
    visits.to_csv(a.out / "map_visits.csv", index=False)
    season.to_csv(a.out / "recording_season.csv", index=False)
    print(f"map_visits.csv: {len(visits)} recordings, {visits['projid'].nunique()} "
          f"participants; recording_season.csv: {len(season)} recordings")


if __name__ == "__main__":
    main()
