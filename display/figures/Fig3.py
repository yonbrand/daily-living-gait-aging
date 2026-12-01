"""Figure 3: daily-living gait against clinic gait speed.

a, cross-validated Harrell's c of four Cox models on the matched cohort: baseline
covariates (age, sex, education, season, wear days, device), + clinic gait speed,
+ DLGI, + both, fully nested (scores refitted in each training fold, 20 x 5-fold CV).
b, the reciprocal changes in c with bootstrap 95% CIs (500 replicates rerunning the
pipeline); stars are Benjamini-Hochberg q across the eight comparisons drawn.
Mirrors rush_pipeline aging/paper_build/make_fig2_clinic_ladder.py at Nature print size
(180 mm, Arial 6-7 pt; 3d2596a). Reads results/fig3_nested/metrics.csv; writes
output/figures/Fig3.png (+ PDF) and output/figure_data/Fig3.csv.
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
FIG_W_IN = 6.15     # canvas width so the saved (tight) figure is 180 mm wide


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
    """Rows from the fully nested pipeline (analyses/fig3_nested): facet scores, DLGI
    weights and standardization refitted in every training fold, c averaged over 20
    repeats of five-fold CV, CIs and p from 500 bootstrap replicates rerunning it all."""
    nest = pd.read_csv(paths.results / "fig3_nested" / "metrics.csv").set_index("outcome")
    rows = []
    for oc, label in ORDER:
        r = nest.loc[oc]
        if int(r.boot_ok) < 0.95 * 500:
            raise RuntimeError(f"{oc}: only {int(r.boot_ok)} bootstrap replicates succeeded")
        rows.append({
            "outcome": oc, "label": label, "n": int(r.n), "events": int(r.events),
            "c_base": r.M0_c, "c_clinic": r.M1_c, "c_gi": r.M2_c, "c_both": r.M3_c,
            "dc_gi_beyond_clinic": r.d_gi_beyond_clinic, "gbc_lo": r.gi_beyond_clinic_lo,
            "gbc_hi": r.gi_beyond_clinic_hi, "p_gi_beyond_clinic": r.gi_beyond_clinic_p,
            "dc_clinic_beyond_gi": r.d_clinic_beyond_gi, "cbg_lo": r.clinic_beyond_gi_lo,
            "cbg_hi": r.clinic_beyond_gi_hi, "p_clinic_beyond_gi": r.clinic_beyond_gi_p})
    d = pd.DataFrame(rows)
    n = len(d)
    q = bh(list(d.p_gi_beyond_clinic) + list(d.p_clinic_beyond_gi))
    d["q_gi_beyond_clinic"], d["q_clinic_beyond_gi"] = q[:n], q[n:]
    return d


def figure(d, path):
    # Nature print size: 180 mm wide once bbox_inches="tight" adds the outcome labels
    # and the panel-b legend; Arial 6-7 pt, panel letters 8 pt
    rc = {
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"],
        "mathtext.fontset": "custom", "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "font.size": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "savefig.dpi": DPI,
    }
    with plt.rc_context(rc):
        _figure(d, path)


def _figure(d, path):
    dd = d[::-1].reset_index(drop=True)          # first outcome at the top
    y = np.arange(len(dd))
    off = 0.17
    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(FIG_W_IN, FIG_W_IN * 3.5 / 9.0),
        gridspec_kw={"width_ratios": [1.32, 1.0], "wspace": 0.08})
    for yi, r in zip(y, dd.itertuples()):
        pts = [r.c_base, r.c_clinic, r.c_gi, r.c_both]
        ax.plot([min(pts), max(pts)], [yi, yi], color="#d9d9d9", lw=1.5, zorder=1)
        ax.scatter([r.c_base], [yi], s=30, facecolor=C_BASE, edgecolor=E_BASE,
                   linewidth=0.9, zorder=3)
        for val, col, z in ((r.c_clinic, C_CLINIC, 4), (r.c_gi, C_GI, 5),
                            (r.c_both, C_BOTH, 6)):
            ax.scatter([val], [yi], s=36 if col != C_BOTH else 22, color=col, zorder=z,
                       edgecolor="white", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(["%s\n(n = %d, %d events)" % (r.label[:1].upper() + r.label[1:], r.n, r.events)
                        for r in dd.itertuples()], fontsize=6)
    ax.set_ylim(-0.6, len(dd) - 0.4)
    ax.set_xlabel("Cross-validated Harrell's $c$")
    ax.text(-0.01, 1.045, "a", transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="bottom", ha="right")
    bx.axvline(0, color="#333333", lw=0.6, zorder=3)
    for yi, r in zip(y, dd.itertuples()):
        for dy, val, lo, hi, col, q in (
                (+off, r.dc_gi_beyond_clinic, r.gbc_lo, r.gbc_hi, C_GI,
                 r.q_gi_beyond_clinic),
                (-off, r.dc_clinic_beyond_gi, r.cbg_lo, r.cbg_hi, C_CLINIC,
                 r.q_clinic_beyond_gi)):
            bx.barh(yi + dy, val, height=0.3, color=col, zorder=2)
            bx.plot([lo, hi], [yi + dy, yi + dy], color="#333333", lw=0.7, zorder=4)
            if star(q):
                bx.text(hi + 0.002, yi + dy, star(q), va="center", ha="left",
                        fontsize=7, color="#333333")
    bx.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, color=C_GI, label="DLGI added to\nclinic gait speed"),
        plt.Rectangle((0, 0), 1, 1, color=C_CLINIC, label="Clinic gait speed\nadded to DLGI"),
    ], loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=6,
        handlelength=1.0)
    bx.set_yticks(y)
    bx.set_yticklabels([])
    bx.set_ylim(-0.6, len(dd) - 0.4)
    bx.set_xlabel("Change in $c$")
    bx.text(-0.01, 1.045, "b", transform=bx.transAxes, fontsize=8,
            fontweight="bold", va="bottom", ha="right")
    fig.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markersize=5, markerfacecolor=C_BASE,
               markeredgecolor=E_BASE, markeredgewidth=0.9, label="Baseline"),
        Line2D([0], [0], marker="o", color="w", markersize=5.5, markerfacecolor=C_CLINIC,
               label="+ clinic gait speed"),
        Line2D([0], [0], marker="o", color="w", markersize=5.5, markerfacecolor=C_GI,
               label="+ DLGI"),
        Line2D([0], [0], marker="o", color="w", markersize=4.2, markerfacecolor=C_BOTH,
               label="+ both"),
    ], loc="lower center", bbox_to_anchor=(0.5, 0.955), ncol=4, frameon=False,
        fontsize=6.5, handletextpad=0.35, columnspacing=1.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=DPI)
    with plt.rc_context({"pdf.fonttype": 42}):          # editable text for the journal
        fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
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
