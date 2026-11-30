"""Labels and number formats shared by Extended Data Table 3 and Supplementary Table 10."""
from __future__ import annotations

from display.labels import FACET_ORDER, flabel

ROWS = [(k, flabel(k, " ")) for k in [*FACET_ORDER, "PA", "MI"]]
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
