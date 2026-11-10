"""Labels and number formats shared by Extended Data Table 3 and Supplementary Table S10."""
from __future__ import annotations

ROWS = [("L1", "F1 performance"), ("L2", "F2 gait quantity"),
        ("L3", "F3 within-bout variability"), ("L4", "F4 bout-to-bout variability"),
        ("L5", "F5 distributional structure and stability"),
        ("PA", "Physical activity"), ("SLEEP", "Sleep"),
        ("CIRC", "Circadian rest-activity rhythm"), ("MI", "DLGI"),
        ("GSI", "Global Sensor Index")]
LABEL = dict(ROWS)


def signed(x, zero_sign=True):
    """Whole years with an explicit sign; a zero prints '+0' or '0'."""
    v = int(round(float(x)))
    if v == 0:
        return "+0" if zero_sign else "0"
    return f"{v:+d}"


def pfmt(p):
    """3 dp below 0.01, '>0.99' above 0.99, else 2 dp."""
    if p > 0.99:
        return ">0.99"
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
