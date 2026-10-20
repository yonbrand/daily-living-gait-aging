"""NHANES public-use linked mortality (2019 release) -> seqn, event, time_years.

    python -m dlgait.cohorts.nhanes_build.mortality --cache-dir <dir> --out <nhanes_mortality.csv>

Mortality-eligible records only (ELIGSTAT == 1). event = MORTSTAT (1 died); time is
PERMTH_EXM / 12, person-years from the examination, when the accelerometer was
issued. Same-month deaths (time 0) are kept.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dlgait.cohorts.nhanes_build import CYCLES
from dlgait.cohorts.nhanes_build.download import fetch_mortality

# NCHS public-use fixed-width layout, 0-based half-open columns.
COLSPECS = [(0, 6), (14, 15), (15, 16), (16, 19), (19, 20), (20, 21), (42, 45), (45, 48)]
NAMES = ["SEQN", "ELIGSTAT", "MORTSTAT", "UCOD_LEADING", "DIABETES",
         "HYPERTEN", "PERMTH_INT", "PERMTH_EXM"]


def read_lmf(path: Path) -> pd.DataFrame:
    with open(path, encoding="ascii", errors="replace") as f:
        return pd.read_fwf(f, colspecs=COLSPECS, names=NAMES, na_values=["."])


def build_mortality(cache_dir: Path) -> pd.DataFrame:
    frames = []
    for cycle in CYCLES:
        df = read_lmf(fetch_mortality(cycle, cache_dir))
        df = df[df["ELIGSTAT"] == 1]
        out = pd.DataFrame({
            "seqn": df["SEQN"].astype("int64"),
            "event": pd.to_numeric(df["MORTSTAT"], errors="coerce"),
            "time_years": pd.to_numeric(df["PERMTH_EXM"], errors="coerce") / 12.0,
            "cycle": cycle})
        out = out.dropna(subset=["event", "time_years"])
        out = out[out["time_years"] >= 0]
        out["event"] = out["event"].astype(int)
        if not out["event"].isin([0, 1]).all():
            raise RuntimeError("MORTSTAT outside {0, 1}: check the column layout")
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    m = build_mortality(a.cache_dir)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(a.out, index=False)
    print(f"[mortality] eligible={len(m)} deaths={int(m['event'].sum())} -> {a.out}")
    for cyc, g in m.groupby("cycle"):
        print(f"  {cyc}: n={len(g)} deaths={int(g['event'].sum())}")


if __name__ == "__main__":
    main()
