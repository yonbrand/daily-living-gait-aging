"""Cell formatting shared by the group A table writers."""
from __future__ import annotations

import csv
from decimal import ROUND_HALF_UP, Decimal


def num(x, dp=3, plus=False, pre=None, half_up=False):
    """Fixed-point string; `pre` rounds first (the printed tables were formatted from
    values already stored at 4 dp). half_up rounds that stored value half away from
    zero, as the tables regenerated for draft 23_11 were (-0.1175 -> -0.118). A rounded
    zero prints unsigned, or as +0.000 when plus."""
    if pre is not None:
        x = round(float(x), pre)
    if half_up:
        x = float(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-dp),
                                                   rounding=ROUND_HALF_UP))
    s = f"{x:+.{dp}f}" if plus else f"{x:.{dp}f}"
    if s.startswith("-") and float(s) == 0:
        s = ("+" if plus else "") + s[1:]
    return s


def pval(p):
    """<0.001; 3 dp below 0.01; else 2 dp, or 3 dp where 2 dp would read 0.05."""
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return f"{p:.3f}"
    s = f"{p:.2f}"
    return f"{p:.3f}" if s == "0.05" else s


def write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"[table] {path}")
