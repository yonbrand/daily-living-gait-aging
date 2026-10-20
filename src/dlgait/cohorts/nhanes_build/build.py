"""Build the NHANES subject summary from the extraction outputs.

    python -m dlgait.cohorts.nhanes_build.build --features <dir> --out-dir <dir>
        [--circadian <nhanes_circadian_rar.csv>]

<features> holds bouts/, windows/, daily_pa/, daily_sleep/ and rar/ written by
`extract`. The first call aggregates them (dlgait.extraction.aggregate_subjects, with
histogram bins) to <out-dir>/subject_features.csv, which `circadian` reads; it is
reused on later calls. With --circadian the six rest-activity columns are replaced by
the MIMS-based values (status "ok" only; participants without one get NaN, never the
ENMO value), circ_v2_matched flags who has one, and the result is written to
<out-dir>/subject_summary_full.csv (paths.nhanes.summary). rar_sri is kept.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dlgait.extraction.aggregate_subjects import aggregate_from_directory

KEY = "projid"           # NHANES seqn
RAR_COLS = ["rar_is", "rar_iv", "rar_l5", "rar_m10", "rar_ra", "rar_l5_onset_hour"]
FLAG = "circ_v2_matched"
FEATURES_CSV = "subject_features.csv"
SUMMARY_CSV = "subject_summary_full.csv"


def aggregate(features: Path) -> pd.DataFrame:
    """One row per participant (flat layout), keys as int64."""
    ss = aggregate_from_directory(str(features), include_hist_bins=True)
    for k in ("projid", "fu_year"):
        ss[k] = pd.to_numeric(ss[k], errors="raise").astype("int64")
    return ss


def circadian(path: Path) -> pd.DataFrame:
    """MIMS rest-activity metrics with status "ok", indexed by seqn (unique)."""
    c = pd.read_csv(path)
    c = c[c["status"] == "ok"]
    if c["seqn"].isna().any() or c["seqn"].duplicated().any():
        raise ValueError(f"{path}: seqn must be present and unique")
    return c.set_index(c["seqn"].astype("int64"))[RAR_COLS]


def merge_circadian(ss: pd.DataFrame, rar: pd.DataFrame) -> pd.DataFrame:
    if ss[KEY].duplicated().any():
        raise ValueError(f"duplicate {KEY} in the subject summary")
    out = ss.copy()
    key = out[KEY].astype("int64")
    for col in RAR_COLS:
        out[col] = key.map(rar[col])
    out[FLAG] = key.isin(rar.index).astype("int64")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--circadian", type=Path, default=None)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    feat = a.out_dir / FEATURES_CSV
    if feat.exists():
        ss = pd.read_csv(feat, low_memory=False, float_precision="round_trip")
        print(f"[build] reusing {feat}")
    else:
        ss = aggregate(a.features)
        ss.to_csv(feat, index=False)
        print(f"[build] {len(ss)} participants -> {feat}")
    if a.circadian is None:
        print("[build] next: circadian --summary", feat)
        return
    out = merge_circadian(ss, circadian(a.circadian))
    out.to_csv(a.out_dir / SUMMARY_CSV, index=False)
    print(f"[build] {len(out)} participants, {int(out[FLAG].sum())} with MIMS "
          f"rest-activity metrics -> {a.out_dir / SUMMARY_CSV}")


if __name__ == "__main__":
    main()
