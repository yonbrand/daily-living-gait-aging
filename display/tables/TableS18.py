"""Supplementary Table 18: incident hazard ratios under the confirmed (primary) and
first-crossing onset rules. Reads results/map_incident/incident_cox_{confirmed,first}.csv."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from display.tables._outcomes import OUTCOMES, write

ROWS = [("L1", "F1 performance"), ("L2", "F2 gait quantity"),
        ("L3", "F3 within-bout variability"), ("L4", "F4 bout-to-bout variability"),
        ("L5", "F5 distributional structure and stability"), ("PA", "Physical activity"),
        ("SLEEP", "Sleep"), ("CIRC", "Circadian rest-activity rhythm"), ("MI", "DLGI"),
        ("GSI", "Global Sensor Index")]


def hr(r):
    return f"{r['HR']:.2f} ({r['ci_lo']:.2f} to {r['ci_hi']:.2f})"


def main(paths=None):
    paths = paths or load_paths()
    d = {rule: pd.read_csv(paths.results / "map_incident" / f"incident_cox_{rule}.csv")
         .set_index(["outcome", "key"]) for rule in ("confirmed", "first")}
    out = [["Outcome", "Measure", "Hazard ratio, confirmed onset (95% CI)",
            "Hazard ratio, first crossing (95% CI)", "Difference"]]
    for oc, lab in OUTCOMES[1:]:
        a, b = d["confirmed"].loc[oc], d["first"].loc[oc]
        if a["n"].max() != b["n"].max():
            raise RuntimeError(f"{oc}: the two rules do not share an at-risk set")
        head = (f"{lab} (n = {int(a['n'].max())}; {int(a['events'].max())} vs "
                f"{int(b['events'].max())} events)")
        for k, name in ROWS:
            ra, rb = a.loc[k], b.loc[k]
            out.append([head, name, hr(ra), hr(rb), f"{rb['HR'] - ra['HR']:+.2f}"])
    write(out, paths.tables / "TableS18.csv")


if __name__ == "__main__":
    main()
