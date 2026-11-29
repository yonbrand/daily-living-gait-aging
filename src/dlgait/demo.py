"""`python run.py demo`: the scoring pipeline on 200 public NHANES participants.

Reads demo/nhanes_demo.csv (public-use NHANES 2011-2014; see tools/make_nhanes_demo.py),
scores the five gait facets (PC1 per facet, signs aligned to the frozen MAP loadings),
the DLGI (frozen NHANES weights) and physical activity with the same functions as the
analyses, and tabulates each score's Spearman correlation with age and sex (the layout of
Extended Data Fig. 3). Writes demo_output/demo_scores.csv and demo_output/demo_age_sex.csv
and compares both, byte for byte, with demo/expected/. Needs no configuration, no MAP data
and no GPU; runs in seconds on a CPU.

The demo checks that the installation reproduces the code's behaviour; with 200
participants its estimates are not the manuscript's.
"""
from __future__ import annotations

import filecmp
import json
import time
from pathlib import Path

import pandas as pd

from dlgait.cohorts.nhanes import FROZEN_MAP_LOADINGS, block_scores
from dlgait.columns import AGE_COL, ID_COL
from dlgait.facets import FACETS
from dlgait.within_person import AGE_SEX_KEYS, age_sex_block

REPO = Path(__file__).resolve().parents[2]
DEMO_IN = REPO / "demo" / "nhanes_demo.csv"
EXPECTED = REPO / "demo" / "expected"
OUT = REPO / "demo_output"
NAMES = {"L2": "F1 gait quantity", "L1": "F2 gait bout characteristics",
         "L3": "F3 within-bout variability", "L4": "F4 bout-to-bout variability",
         "L5": "F5 distribution shape and day-to-day variability",
         "PA": "Physical activity", "MI": "DLGI"}
ORDER = ["L2", "L1", "L3", "L4", "L5", "PA", "MI"]
DECIMALS = 6


def _write(df: pd.DataFrame, path: Path) -> None:
    df.round(DECIMALS).to_csv(path, index=False, float_format=f"%.{DECIMALS}f",
                              lineterminator="\n")


def main(out: Path = OUT) -> int:
    t0 = time.time()
    df = pd.read_csv(DEMO_IN).rename(columns={"seqn": ID_COL})
    with open(FROZEN_MAP_LOADINGS, encoding="utf-8") as f:
        ref = json.load(f)["loadings"]
    scores = block_scores(df, ref)
    keys = [k for k in [*FACETS, "MI", "PA"] if k in scores.columns]
    absent = sorted(set(AGE_SEX_KEYS) - set(keys))
    if absent:
        raise RuntimeError(f"demo: scores not built for {absent}")
    frame = pd.concat([df[[ID_COL, AGE_COL, "msex"]], scores[keys]], axis=1)
    out.mkdir(exist_ok=True)
    _write(frame[[ID_COL, AGE_COL, "msex", *ORDER]].rename(columns={ID_COL: "seqn"}),
           out / "demo_scores.csv")
    tab, n, _ = age_sex_block(frame, {k: k for k in keys}, "NHANES demo")
    tab["measure"] = tab["key"].map(NAMES)
    tab = tab.set_index("key").loc[ORDER].reset_index()
    cols = ["measure", "n", "r_age", "p_age", "r_sex", "p_sex", "rho_age_men",
            "rho_age_women", "r_agexsex", "p_agexsex"]
    _write(tab[cols], out / "demo_age_sex.csv")

    print(f"demo: {len(df)} participants, {n} scored on every measure")
    print(tab[["measure", "r_age", "r_sex"]].round(2).to_string(index=False))
    ok = True
    for name in ("demo_scores.csv", "demo_age_sex.csv"):
        exp = EXPECTED / name
        same = exp.exists() and filecmp.cmp(out / name, exp, shallow=False)
        ok &= same
        print(f"{name:18s} {'matches' if same else 'DIFFERS from'} demo/expected/{name}")
    print(f"demo finished in {time.time() - t0:.1f} s: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1
