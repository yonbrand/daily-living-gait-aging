"""Correlation of person-specific decline rates, clinic walk vs DLGI, from a bivariate
mixed model rather than from correlating per-person slope estimates (each from 2-5
visits, so noise attenuates that correlation toward zero).

The long input pairs the DLGI with the clinic walk at every matched visit, each on its
own baseline-SD ruler. The model is fitted in R (nlme) by bivariate_slopes.R, because
statsmodels cannot fit a measure-specific residual variance; see that file for the
model. Wrist-only covariates (season harmonics, wear days, device) enter as w_* columns
that are zero on clinic rows, so the clinic walk is never adjusted for them.

Needs R >= 4 with nlme and MASS. Rscript is taken from the RSCRIPT environment variable,
else from PATH.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from dlgait.columns import AGE_COL, CLINIC_REF, DEVICE_COL, ID_COL, SEASON_COLS, WEAR_COL
from dlgait.stats.lmm import baseline_z

R_SCRIPT = Path(__file__).with_name("bivariate_slopes.R")


def long_pair(long8, key="MI"):
    """Stacked clinic + wrist rows for one wrist measure, each on its own ruler."""
    col = f"pc_{key}"
    need = [ID_COL, AGE_COL, "msex", "educ", DEVICE_COL, *SEASON_COLS, WEAR_COL]
    base = long8[need + [CLINIC_REF, col]].copy()
    base = base.dropna(subset=[ID_COL, AGE_COL, "msex", "educ"])
    base["visit_id"] = base.groupby(ID_COL).cumcount()
    base["age_bar"] = base.groupby(ID_COL)[AGE_COL].transform("mean")
    base["age_dev"] = base[AGE_COL] - base["age_bar"]
    rows = []
    for m, src, wrist in (("clin", CLINIC_REF, False), ("wrist", col, True)):
        cov = [*SEASON_COLS, WEAR_COL] if wrist else []
        s = base.dropna(subset=[src] + cov).copy()
        z = baseline_z(s, src)
        if z is None:
            raise RuntimeError(f"{key}/{m}: degenerate baseline SD")
        s["z"] = z
        s["m"] = m
        for c in [*SEASON_COLS, WEAR_COL]:
            s[f"w_{c}"] = s[c] if wrist else 0.0
        dev = s[DEVICE_COL].astype(str).str.lower().str.contains("gene").astype(float)
        s["w_dev_gene"] = dev if wrist else 0.0
        rows.append(s)
    out = pd.concat(rows, ignore_index=True)
    out["key"] = key
    keep = ["key", ID_COL, "visit_id", "m", "z", "age_dev", "age_bar", "msex", "educ",
            *[c for c in out.columns if c.startswith("w_")]]
    return out[keep].rename(columns={ID_COL: "projid"})


def rscript():
    exe = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    if not exe:
        raise RuntimeError("Rscript not found: set RSCRIPT or put R (>= 4, with nlme "
                           "and MASS) on PATH")
    return exe


def run_r(in_csv, out_csv):
    """Fit the model and bootstrap the CI (about 6 min); writes `out_csv`."""
    exe = rscript()
    env = dict(os.environ)
    # a conda R needs its DLL folders on PATH when called directly
    root = Path(exe).resolve().parent.parent
    extra = [root / p for p in (r"Library\mingw-w64\bin", r"Library\usr\bin",
                                r"Library\bin", r"lib\R\bin\x64")]
    env["PATH"] = os.pathsep.join([str(p) for p in extra if p.is_dir()] + [env["PATH"]])
    r = subprocess.run([exe, str(R_SCRIPT), str(in_csv), str(out_csv)], env=env,
                       capture_output=True, text=True)
    print(r.stdout, end="")
    if r.returncode != 0:
        raise RuntimeError(f"R failed:\n{r.stderr[-3000:]}")
