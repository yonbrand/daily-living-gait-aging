"""Supplementary Table S2: PC1 share of variance per block in MAP and NHANES and transfer
of the MAP loadings to NHANES 65+. Reads results/nhanes_structure/."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from display.tables._format import num, write

HEADER = ["Facet or measure", "MAP", "NHANES (20+)", "NHANES (65+)", "MAP - NHANES (65+)",
          "95% CI", "Loading congruence, MAP vs NHANES (65+)",
          "Score correlation, MAP vs NHANES loadings (65+)"]
NAMES = {"L1": "Typical performance", "L2": "Gait quantity",
         "L3": "Within-bout variability", "L4": "Bout-to-bout variability",
         "L5": "Distributional structure and stability", "DLGI": "DLGI",
         "PA": "Physical activity", "SLEEP": "Sleep",
         "CIRC": "Circadian rest-activity rhythm"}


def _row(key, vals):
    m, n20, n65, d, lo, hi, phi, r = vals
    return [NAMES[key], num(m, 2), num(n20, 2), num(n65, 2), num(d, 2),
            f"{num(lo, 2)} to {num(hi, 2)}", num(phi, 2), num(r, 2)]


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "nhanes_structure"
    c65 = pd.read_csv(res / "level_congruence_65.csv").set_index("level")
    c20 = pd.read_csv(res / "level_congruence_20.csv").set_index("level")
    fd = pd.read_csv(res / "pcvar_facet_diff.csv").set_index("block")
    g = pd.read_csv(res / "dlgi_variance.csv").iloc[0]
    ng = pd.read_csv(res / "nongait_congruence.csv").set_index("measure")
    n20 = pd.read_csv(res / "nongait_share_20.csv").iloc[0]
    nd = pd.read_csv(res / "pcvar_nongait_diff.csv").set_index("domain")
    rows = [HEADER]
    for k in ["L1", "L2", "L3", "L4", "L5"]:
        rows.append(_row(k, (c65.loc[k, "pc1_var_rush"], c20.loc[k, "pc1_var_nhanes"],
                             c65.loc[k, "pc1_var_nhanes"], fd.loc[k, "diff"],
                             fd.loc[k, "ci_lo"], fd.loc[k, "ci_hi"],
                             c65.loc[k, "tucker_phi"],
                             c65.loc[k, "score_corr_independent_vs_transport"])))
    rows.append(_row("DLGI", (g["map"], g["nhanes_20plus"], g["nhanes_65plus"],
                              g["diff_map_minus_65"], g["diff_lo"], g["diff_hi"],
                              g["congruence_65"], g["score_corr_65"])))
    for k in ["PA", "SLEEP", "CIRC"]:
        rows.append(_row(k, (ng.loc[k, "pc1_map"], n20[k], ng.loc[k, "pc1_nhanes65"],
                             nd.loc[k, "diff"], nd.loc[k, "ci_lo"], nd.loc[k, "ci_hi"],
                             ng.loc[k, "congruence_65"], ng.loc[k, "score_corr_65"])))
    write(rows, paths.tables / "TableS2.csv")


if __name__ == "__main__":
    main()
