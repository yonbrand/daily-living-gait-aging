"""Shared reading and cell formatting for the MAP outcome tables (group B)."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

OUTCOMES = [("mortality", "All-cause mortality"),
            ("parkinsonism_yn", "Incident parkinsonism"),
            ("mobility_disability_binary", "Incident mobility disability"),
            ("cognitive_impairment", "Incident cognitive impairment")]


def load_hr(paths, rule="confirmed"):
    """Mortality and incident rows in one frame keyed by (outcome, key)."""
    m = pd.read_csv(paths.results / "map_mortality" / "mortality_forest.csv")
    m["outcome"] = "mortality"
    i = pd.read_csv(paths.results / "map_incident" / f"incident_cox_{rule}.csv")
    return pd.concat([m, i], ignore_index=True)


def bh(p):
    return multipletests(np.asarray(p, dtype=float), method="fdr_bh")[1]


def dec(x, dp=3):
    """Signed fixed point; a value rounding to zero from below prints unsigned."""
    s = f"{x:+.{dp}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def pval(p, gt99=False):
    """<0.001; 3 dp below 0.01 (0.010 prints 0.01); 2 dp otherwise, 3 dp where 2 dp
    would read 0.05."""
    if p < 0.001:
        return "<0.001"
    if gt99 and p > 0.99:
        return "> 0.99"
    if p < 0.01:
        s = f"{p:.3f}"
        return s[:-1] if s == "0.010" else s
    s = f"{p:.2f}"
    return f"{p:.3f}" if s == "0.05" else s


def write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"[table] {path}")
