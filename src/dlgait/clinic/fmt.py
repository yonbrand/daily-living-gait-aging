"""Number formats of the printed group-C tables."""
from __future__ import annotations

import csv
from pathlib import Path


def fmt_p(x):
    """<0.001; 3 dp below 0.01; 2 dp otherwise (3 if that would print 0.05); >0.99."""
    x = float(x)
    if x < 0.001:
        return "<0.001"
    if x > 0.99:
        return ">0.99"
    if x < 0.01:
        return f"{x:.3f}"
    v = f"{x:.2f}"
    return f"{x:.3f}" if v == "0.05" else v


def f(v, nd):
    """Fixed decimals with negative zero printed unsigned."""
    s = f"{v:.{nd}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def est_ci(d, lo, hi, nd):
    return f"{f(d, nd)} ({f(lo, nd)} to {f(hi, nd)})"


def write_table(rows, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
    print(f"[table] {path}")
