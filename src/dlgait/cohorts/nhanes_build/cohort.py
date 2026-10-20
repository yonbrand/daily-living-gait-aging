"""The NHANES analysis cohort: participants aged 20+ with valid raw accelerometry.

    python -m dlgait.cohorts.nhanes_build.cohort --cache-dir <dir> --out-dir <dir>

Funnel (both cycles): RIDAGEYR >= 20 (11,329) -> PAXSTS == 1 in the PAM header file,
i.e. raw 80 Hz data released (9,504). No outcome is required. Writes
cohort_demographics.csv (the participant list `extract` reads), cohort_seqn.txt and
coverage_report.txt.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dlgait.cohorts.nhanes import read_xpt
from dlgait.cohorts.nhanes_build import CYCLES, MIN_AGE
from dlgait.cohorts.nhanes_build.download import fetch_xpt

DEMO_KEEP = {"SEQN": "seqn", "RIDAGEYR": "age", "RIAGENDR": "sex", "DMDEDUC2": "educ"}
EDUC_VALID = {1, 2, 3, 4, 5}
PAXSTS_VALID = 1
# Coverage flags reported alongside the cohort (not used for selection).
PFQ_ITEMS, PFQ_VALID = ["PFQ061B", "PFQ061C"], {1, 2, 3, 4, 5}
CFQ_ITEMS = ["CFDCST1", "CFDCST2", "CFDCST3", "CFDCSR", "CFDAST", "CFDDS"]
COLUMNS = ["seqn", "cycle", "age", "sex", "educ", "has_educ",
           "has_cognition", "has_mobility", "has_accel"]


def _any_valid(df, cols, valid=None):
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return pd.Series(False, index=df.index)
    sub = df[cols]
    return (sub.notna() if valid is None else sub.isin(valid)).any(axis=1)


def _flag(demo, path, name, fn):
    """Left-join a per-SEQN boolean flag; absent -> False."""
    if path is not None:
        x = read_xpt(path)
        demo = demo.merge(pd.DataFrame({"seqn": x["SEQN"], name: fn(x)}),
                          on="seqn", how="left")
    demo[name] = demo.get(name, False)
    demo[name] = demo[name].eq(True)
    return demo


def build_cycle(cycle: str, cache_dir: Path, min_age=MIN_AGE) -> pd.DataFrame:
    demo = read_xpt(fetch_xpt("DEMO", cycle, cache_dir))
    demo = demo[list(DEMO_KEEP)].rename(columns=DEMO_KEEP)
    demo = demo[demo["age"] >= min_age].copy()
    demo["cycle"] = cycle
    demo["has_educ"] = demo["educ"].isin(EDUC_VALID)
    demo = _flag(demo, fetch_xpt("PFQ", cycle, cache_dir), "has_mobility",
                 lambda x: _any_valid(x, PFQ_ITEMS, PFQ_VALID))
    demo = _flag(demo, fetch_xpt("CFQ", cycle, cache_dir), "has_cognition",
                 lambda x: _any_valid(x, CFQ_ITEMS))
    paxhd = fetch_xpt("PAXHD", cycle, cache_dir)
    demo = _flag(demo, paxhd, "has_accel", lambda x: x["PAXSTS"].eq(PAXSTS_VALID))
    return demo


def build_cohort(cache_dir: Path, min_age=MIN_AGE):
    """(cohort, funnel): one row per participant aged >= min_age with valid raw
    accelerometry, sorted by seqn."""
    allage = pd.concat([build_cycle(c, cache_dir, min_age) for c in CYCLES],
                       ignore_index=True)
    cohort = allage[allage["has_accel"]]
    cohort = cohort[COLUMNS].sort_values("seqn").reset_index(drop=True)
    return cohort, {"age": len(allage), "accel": len(cohort)}


def report(cohort, funnel, min_age=MIN_AGE) -> str:
    lines = [f"NHANES 2011-2014 cohort (age >= {min_age})",
             f"  age filter (both cycles):      {funnel['age']}",
             f"  -> valid raw accel (PAXSTS==1): {funnel['accel']}",
             f"  with valid education: {int(cohort['has_educ'].sum())}",
             f"  with cognition (CFQ, 2011-2012 only): {int(cohort['has_cognition'].sum())}",
             f"  with mobility (PFQ): {int(cohort['has_mobility'].sum())}",
             "  by cycle:"]
    for cyc, n in cohort["cycle"].value_counts().sort_index().items():
        lines.append(f"    {cyc}: {n}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    cohort, funnel = build_cohort(a.cache_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(a.out_dir / "cohort_demographics.csv", index=False)
    cohort["seqn"].to_csv(a.out_dir / "cohort_seqn.txt", index=False, header=False)
    text = report(cohort, funnel)
    (a.out_dir / "coverage_report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
