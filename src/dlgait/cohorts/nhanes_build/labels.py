"""Per-participant NHANES labels, keyed by seqn, coded as in the MAP tables.

    python -m dlgait.cohorts.nhanes_build.labels --cache-dir <dir> --out <nhanes_labels.csv>

One row per DEMO participant (all ages, both cycles):
  age_at_visit  RIDAGEYR (top-coded at 80)
  msex          1 male, 0 female (RIAGENDR)
  educ          DMDEDUC2 category -> approximate years {1:6, 2:10, 3:12, 4:14, 5:16};
                refused / don't know -> NaN
  mobility_disability_binary  PFQ061B (1/4 mile) or PFQ061C (10 steps): 1 if either
                is some/much difficulty/unable, 0 if both are no difficulty, else NaN
  cogn_global   mean z of CERAD immediate (sum of 3 trials), CERAD delayed, animal
                fluency and DSST; all four required (2011-2012, 60+ only)
  grip_kg       MGDCGSZ combined grip strength
  ridreth3, pir, season (RIDEXMON), body measures (BMX), smoking (SMQ), and 0/1
  dummies for season and race/ethnicity (NaN when the code is missing).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dlgait.cohorts.nhanes import read_xpt
from dlgait.cohorts.nhanes_build import CYCLES
from dlgait.cohorts.nhanes_build.download import fetch_xpt

EDUC_YEARS = {1: 6, 2: 10, 3: 12, 4: 14, 5: 16}
PFQ_DIFFICULTY = {2, 3, 4}
PFQ_NONE = 1
CERAD_IMMEDIATE = ["CFDCST1", "CFDCST2", "CFDCST3"]
CFQ_DELAYED, CFQ_FLUENCY, CFQ_DSST = "CFDCSR", "CFDAST", "CFDDS"
GRIP_COMBINED = "MGDCGSZ"
BMX_MAP = {"BMXHT": "height_cm", "BMXLEG": "leg_len_cm", "BMXBMI": "bmi",
           "BMXWT": "weight_kg", "BMXWAIST": "waist_cm"}
DEMO_EXTRA = {"RIDRETH3": "ridreth3", "INDFMPIR": "pir", "RIDEXMON": "season"}
SMOKE_INVALID = {7, 9}
# RIDRETH3 codes; reference = non-Hispanic White (3).
RACE_DUMMIES = {"eth_hispanic": {1, 2}, "eth_black": {4}, "eth_asian": {6},
                "eth_other": {7}}
RACE_DOMAIN = {1, 2, 3, 4, 6, 7}


def _z(s):
    s = pd.to_numeric(s, errors="coerce")
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and np.isfinite(sd) else s * np.nan


def _read(stem, cycle, cache_dir):
    p = fetch_xpt(stem, cycle, cache_dir)
    return None if p is None else read_xpt(p)


def _mobility(pfq):
    p = pfq.set_index(pfq["SEQN"].astype("int64"))
    b = pd.to_numeric(p.get("PFQ061B"), errors="coerce")
    c = pd.to_numeric(p.get("PFQ061C"), errors="coerce")
    mob = pd.Series(np.nan, index=p.index)
    mob[(b == PFQ_NONE) & (c == PFQ_NONE)] = 0.0
    mob[b.isin(PFQ_DIFFICULTY) | c.isin(PFQ_DIFFICULTY)] = 1.0
    return mob.rename("mobility_disability_binary")


def _cognition(cfq):
    c = cfq.set_index(cfq["SEQN"].astype("int64"))
    imm = sum(pd.to_numeric(c.get(k), errors="coerce") for k in CERAD_IMMEDIATE)
    comp = pd.concat([_z(imm), _z(c.get(CFQ_DELAYED)), _z(c.get(CFQ_FLUENCY)),
                      _z(c.get(CFQ_DSST))], axis=1)
    return comp.mean(axis=1, skipna=False).rename("cogn_global")


def cycle_labels(cycle: str, cache_dir: Path) -> pd.DataFrame:
    demo = _read("DEMO", cycle, cache_dir)
    out = pd.DataFrame({"seqn": demo["SEQN"].astype("int64")})
    out["cycle"] = cycle
    out["age_at_visit"] = pd.to_numeric(demo["RIDAGEYR"], errors="coerce")
    out["msex"] = pd.to_numeric(demo["RIAGENDR"], errors="coerce").map({1: 1.0, 2: 0.0})
    out["educ"] = pd.to_numeric(demo["DMDEDUC2"], errors="coerce").map(EDUC_YEARS)

    pfq = _read("PFQ", cycle, cache_dir)
    if pfq is not None:
        out = out.merge(_mobility(pfq), left_on="seqn", right_index=True, how="left")
    cfq = _read("CFQ", cycle, cache_dir)
    if cfq is not None:
        out = out.merge(_cognition(cfq), left_on="seqn", right_index=True, how="left")
    mgx = _read("MGX", cycle, cache_dir)
    if mgx is not None and GRIP_COMBINED in mgx.columns:
        out = out.merge(pd.DataFrame({
            "seqn": mgx["SEQN"].astype("int64"),
            "grip_kg": pd.to_numeric(mgx[GRIP_COMBINED], errors="coerce")}),
            on="seqn", how="left")

    for src, dst in DEMO_EXTRA.items():
        out[dst] = (pd.to_numeric(demo[src], errors="coerce").values
                    if src in demo.columns else np.nan)

    bmx = _read("BMX", cycle, cache_dir)
    missing = [v for v in BMX_MAP if v not in bmx.columns]
    if missing:
        raise RuntimeError(f"BMX ({cycle}) lacks {missing}")
    b = pd.DataFrame({"seqn": bmx["SEQN"].astype("int64")})
    for src, dst in BMX_MAP.items():
        b[dst] = pd.to_numeric(bmx[src], errors="coerce")
    out = out.merge(b, on="seqn", how="left")

    smq = _read("SMQ", cycle, cache_dir)
    ever = pd.to_numeric(smq["SMQ020"], errors="coerce")
    ever = ever.where(~ever.isin(SMOKE_INVALID)).map({1: 1.0, 2: 0.0})
    now = pd.to_numeric(smq["SMQ040"], errors="coerce")
    now = now.where(~now.isin(SMOKE_INVALID))
    out = out.merge(pd.DataFrame({"seqn": smq["SEQN"].astype("int64"),
                                  "smoke_ever": ever.values, "smoke_now": now.values}),
                    on="seqn", how="left")
    return out


def _dummies(labels):
    """0/1 season and race/ethnicity columns; NaN when the code is missing or
    unexpected, so such rows drop rather than join the reference category."""
    season = pd.to_numeric(labels.get("season"), errors="coerce")
    labels["season_summer"] = np.where(season == 2, 1.0,
                                       np.where(season == 1, 0.0, np.nan))
    race = pd.to_numeric(labels.get("ridreth3"), errors="coerce")
    valid = race.isin(RACE_DOMAIN)
    for col, codes in RACE_DUMMIES.items():
        labels[col] = np.where(~valid, np.nan, race.isin(codes).astype(float))


def build_labels(cache_dir: Path) -> pd.DataFrame:
    labels = pd.concat([cycle_labels(c, cache_dir) for c in CYCLES], ignore_index=True)
    _dummies(labels)
    return labels


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    labels = build_labels(a.cache_dir)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(a.out, index=False)
    print(f"[labels] N={len(labels)} -> {a.out}")


if __name__ == "__main__":
    main()
