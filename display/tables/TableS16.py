"""Supplementary Table 16: facet discrimination with one component versus enough
components for 80% of variance, both refit within folds. Reads
results/multipc_sensitivity/multipc_sensitivity.csv."""
from __future__ import annotations

import pandas as pd

from dlgait.config import load_paths
from display.tables._outcomes import OUTCOMES, dec, pval, write

ROWS = [("L1", "F1 typical performance"), ("L2", "F2 gait quantity"),
        ("L3", "F3 within-bout variability"), ("L4", "F4 bout-to-bout variability"),
        ("L5", "F5 distributional structure and stability")]


def P(p):
    s = pval(p, gt99=True)
    if s.startswith("<"):
        return f"P < {s[1:]}"
    return f"P {s}" if s.startswith(">") else f"P = {s}"


def main(paths=None):
    paths = paths or load_paths()
    d = pd.read_csv(paths.results / "multipc_sensitivity" / "multipc_sensitivity.csv")
    d = d.set_index(["outcome", "facet"])
    out = [["Outcome and facet", "Components", "Cross-validated c, one component",
            "Cross-validated c, components to 80% variance", "Change (95% CI), P"]]
    for oc, lab in OUTCOMES:
        g = d.loc[oc]
        out.append([f"{lab} (n = {int(g['n'].iloc[0])}, {int(g['events'].iloc[0])} events)",
                    "", "", "", ""])
        for k, name in ROWS:
            r = g.loc[k]
            out.append([name, f"{int(r['k'])} of {int(r['n_features'])}",
                        f"{r['c_b_pc1_fold']:.3f}", f"{r['c_c_multipc_fold']:.3f}",
                        f"{dec(r['delta_c_multipc_vs_pc1'])} ({dec(r['dc_lo'])} to "
                        f"{dec(r['dc_hi'])}), {P(r['dc_p'])}"])
    write(out, paths.tables / "TableS16.csv")


if __name__ == "__main__":
    main()
