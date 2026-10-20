"""Figure 3: daily-living gait against clinic gait speed.

a, cross-validated Harrell's c of four Cox models on the matched cohort: baseline
covariates (age, sex, education, season, wear days, device), + clinic gait speed,
+ DLGI, + both. b, the reciprocal changes in c with bootstrap 95% CIs; stars are
Benjamini-Hochberg q across the eight comparisons drawn.
Reads results/clinic_comparison/clinic_incremental.csv; writes output/figures/Fig3.png
and output/figure_data/Fig3.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dlgait.config import load_paths  # noqa: E402
from dlgait.plotting import DPI  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ORDER = [("mortality", "all-cause mortality"),
         ("parkinsonism_yn", "incident parkinsonism"),
         ("mobility_disability_binary", "incident mobility disability"),
         ("cognitive_impairment", "incident cognitive impairment")]
C_BASE, E_BASE = "#FFFFFF", "#555555"
C_CLINIC, C_GI, C_BOTH = "#EE7733", "#AA3377", "#222222"


def bh(p):
    """Benjamini-Hochberg q values, in the order given."""
    p = list(p)
    n = len(p)
    order = sorted(range(n), key=lambda i: p[i])
    q, prev = [0.0] * n, 1.0
    for rank, i in enumerate(reversed(order), start=1):
        prev = min(prev, p[i] * n / (n - rank + 1))
        q[i] = min(1.0, prev)
    return q


def star(q):
    if not np.isfinite(q):
        return ""
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def load(paths):
    inc = pd.read_csv(paths.results / "clinic_comparison" / "clinic_incremental.csv")
    rows = []
    for oc, label in ORDER:
        sub = inc[inc.outcome == oc].set_index("contrast")
        g8, gi, gi_g8, g8_gi = (sub.loc[k] for k in
                                ["G8_alone", "MI_alone", "MI_beyond_G8", "G8_beyond_MI"])
        # nested models must agree on the c of every model they share
        for a, b in ((g8.cv_adj_cov_c_index, gi.cv_adj_cov_c_index),
                     (g8.cv_adj_c_index, gi_g8.cv_adj_cov_c_index),
                     (gi.cv_adj_c_index, g8_gi.cv_adj_cov_c_index),
                     (gi_g8.cv_adj_c_index, g8_gi.cv_adj_c_index)):
            assert np.isclose(a, b), f"{oc}: inconsistent c ({a} vs {b})"
        rows.append({
            "outcome": oc, "label": label, "n": int(g8.n), "events": int(g8.events),
            "c_base": g8.cv_adj_cov_c_index, "c_clinic": g8.cv_adj_c_index,
            "c_gi": gi.cv_adj_c_index, "c_both": gi_g8.cv_adj_c_index,
            "dc_gi_beyond_clinic": gi_g8.delta_c_meas, "gbc_lo": gi_g8.dcm_lo,
            "gbc_hi": gi_g8.dcm_hi, "p_gi_beyond_clinic": gi_g8.dcm_p,
            "dc_clinic_beyond_gi": g8_gi.delta_c_meas, "cbg_lo": g8_gi.dcm_lo,
            "cbg_hi": g8_gi.dcm_hi, "p_clinic_beyond_gi": g8_gi.dcm_p})
    d = pd.DataFrame(rows)
    n = len(d)
    q = bh(list(d.p_gi_beyond_clinic) + list(d.p_clinic_beyond_gi))
    d["q_gi_beyond_clinic"], d["q_clinic_beyond_gi"] = q[:n], q[n:]
    return d


def figure(d, path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8,
        "ytick.major.width": 0.8, "savefig.dpi": DPI})
    dd = d[::-1].reset_index(drop=True)
    y = np.arange(len(dd))
    off = 0.17
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(9.0, 3.5), gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.08})
    for yi, r in zip(y, dd.itertuples()):
        pts = [r.c_base, r.c_clinic, r.c_gi, r.c_both]
        ax.plot([min(pts), max(pts)], [yi, yi], color="#d9d9d9", lw=2.4, zorder=1)
        ax.scatter([r.c_base], [yi], s=70, facecolor=C_BASE, edgecolor=E_BASE,
                   linewidth=1.4, zorder=3)
        for val, col, z in ((r.c_clinic, C_CLINIC, 4), (r.c_gi, C_GI, 5),
                            (r.c_both, C_BOTH, 6)):
            ax.scatter([val], [yi], s=86 if col != C_BOTH else 52, color=col, zorder=z,
                       edgecolor="white", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(["%s\n(n = %d, %d events)" % (r.label, r.n, r.events)
                        for r in dd.itertuples()], fontsize=8.5)
    ax.set_ylim(-0.6, len(dd) - 0.4)
    ax.set_xlabel("Cross-validated Harrell's $c$")
    ax.text(-0.01, 1.045, "a", transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="bottom", ha="right")
    bx.axvline(0, color="#333333", lw=0.8, zorder=3)
    for yi, r in zip(y, dd.itertuples()):
        for dy, val, lo, hi, col, q in (
                (+off, r.dc_gi_beyond_clinic, r.gbc_lo, r.gbc_hi, C_GI,
                 r.q_gi_beyond_clinic),
                (-off, r.dc_clinic_beyond_gi, r.cbg_lo, r.cbg_hi, C_CLINIC,
                 r.q_clinic_beyond_gi)):
            bx.barh(yi + dy, val, height=0.3, color=col, zorder=2)
            bx.plot([lo, hi], [yi + dy, yi + dy], color="#333333", lw=1.0, zorder=4)
            if star(q):
                bx.text(hi + 0.002, yi + dy, star(q), va="center", ha="left",
                        fontsize=9, color="#333333")
    bx.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, color=C_GI, label="DLGI added to\nclinic gait speed"),
        plt.Rectangle((0, 0), 1, 1, color=C_CLINIC, label="clinic gait speed\nadded to DLGI"),
    ], loc="lower right", frameon=False, fontsize=8, handlelength=1.0)
    bx.set_yticks(y)
    bx.set_yticklabels([])
    bx.set_ylim(-0.6, len(dd) - 0.4)
    bx.set_xlabel("Change in $c$")
    bx.text(-0.01, 1.045, "b", transform=bx.transAxes, fontsize=12,
            fontweight="bold", va="bottom", ha="right")
    fig.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markersize=8, markerfacecolor=C_BASE,
               markeredgecolor=E_BASE, label="baseline"),
        Line2D([0], [0], marker="o", color="w", markersize=8.5, markerfacecolor=C_CLINIC,
               label="+ clinic gait speed"),
        Line2D([0], [0], marker="o", color="w", markersize=8.5, markerfacecolor=C_GI,
               label="+ DLGI"),
        Line2D([0], [0], marker="o", color="w", markersize=6.5, markerfacecolor=C_BOTH,
               label="+ both"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.955), ncol=4, frameon=False,
        fontsize=9, handletextpad=0.35, columnspacing=1.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    print(f"[figure] {path}")


def main(paths=None):
    paths = paths or load_paths()
    d = load(paths)
    (paths.output / "figure_data").mkdir(parents=True, exist_ok=True)
    d.to_csv(paths.output / "figure_data" / "Fig3.csv", index=False)
    figure(d, paths.figures / "Fig3.png")


if __name__ == "__main__":
    main()
