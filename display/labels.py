"""Printed names and order of the measures (manuscript numbering).

Internal keys stay L1-L5 (L1 = gait bout characteristics, L2 = gait quantity); only the
printed number and the display order follow the manuscript, where gait quantity is F1.
Reorder at display time only: analysis key lists (and bootstrap RNG order) are unchanged.
"""
from __future__ import annotations

FACET_ORDER = ["L2", "L1", "L3", "L4", "L5"]          # printed F1..F5
FNUM = {"L2": "F1", "L1": "F2", "L3": "F3", "L4": "F4", "L5": "F5"}
FNAME = {"L2": "gait quantity", "L1": "gait bout characteristics",
         "L3": "within-bout variability", "L4": "bout-to-bout variability",
         "L5": "distribution shape and day-to-day variability"}
OTHER = {"MI": "DLGI", "PA": "Physical activity"}
REPORTED_ORDER = [*FACET_ORDER, "MI", "PA"]


def flabel(key, sep="  "):
    """'F1  gait quantity' (sep between number and name); DLGI / Physical activity."""
    if key in FNUM:
        return f"{FNUM[key]}{sep}{FNAME[key]}"
    return OTHER[key]


def name(key):
    """'Gait quantity', 'DLGI', 'Physical activity' (no facet number)."""
    if key in FNAME:
        n = FNAME[key]
        return n[0].upper() + n[1:]
    return OTHER[key]
