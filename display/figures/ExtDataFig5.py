"""Extended Data Fig. 5: cross-sectional age gradients of every measure in NHANES
(ages 65-79, scores fitted on ages 65+) and MAP (first recordings). Reads results/within_person/xsec_curves.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from dlgait import within_person as W
from dlgait.config import load_paths
from dlgait.plotting import COLORS, DPI, plt
from display.figures._spaghetti import paper_style

STYLE = {"L1": ("-", "o"), "L2": ((0, (5, 1)), "s"), "L3": ((0, (3, 1, 1, 1)), "^"),
         "L4": ((0, (1, 1)), "D"), "L5": ((0, (3, 1, 1, 1, 1, 1)), "v"),
         "MI": ("-", None), "GSI": ("-", None), "PA": ((0, (6, 2, 1, 2)), "P"),
         "SLEEP": ((0, (2, 2)), "X"), "CIRC": ((0, (7, 3)), "*")}


def _panel(ax, cur, letter, title):
    for k in W.MEASURES:
        d = cur[cur["measure"] == k]
        if d.empty:
            continue
        x, y = d["age"].to_numpy(), d["value"].to_numpy()
        ls, mk = STYLE[k]
        ax.plot(x, y, color=COLORS[k], ls=ls, lw=4.0 if k == "MI" else 2.2, marker=mk,
                markevery=max(1, len(x) // 6), markersize=6, markeredgecolor="white",
                markeredgewidth=0.6, zorder=5 if k == "MI" else 3,
                solid_capstyle="round", dash_capstyle="round")
    ax.axhline(0, color="#999999", lw=0.8, ls=(0, (4, 4)), zorder=0)
    ax.set_xlabel("age (years)", fontsize=12)
    ax.set_title(title, fontsize=12, pad=6)
    ax.annotate(letter, xy=(0.0, 1.0), xycoords="axes fraction", xytext=(-40, 14),
                textcoords="offset points", fontsize=17, fontweight="bold",
                va="top", ha="left")
    ax.spines[["top", "right"]].set_visible(False)


def main(paths=None):
    paths = paths or load_paths()
    cur = pd.read_csv(paths.results / "within_person" / "xsec_curves.csv")
    paper_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6), sharey=True)
    _panel(axes[0], cur[cur["cohort"] == "NHANES"], "a", "NHANES  cross-sectional")
    _panel(axes[1], cur[cur["cohort"] == "MAP"], "b", "RUSH  cross-sectional")
    ys = cur["value"].to_numpy()
    lo = float(np.floor(min(ys.min(), 0) * 2) / 2) - 0.1
    hi = float(np.ceil(max(ys.max(), 0) * 2) / 2) + 0.1
    axes[0].set_ylim(lo, hi)
    axes[0].set_ylabel("mobility level, referenced to youngest age\n"
                       "(SD units, higher = better)", fontsize=12)
    handles = [Line2D([0], [0], color=COLORS[k], ls=STYLE[k][0],
                      lw=4.0 if k == "MI" else 2.4, marker=STYLE[k][1], markersize=6,
                      markeredgecolor="white", markeredgewidth=0.6, label=W.TITLE[k])
               for k in W.MEASURES]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=10.5, bbox_to_anchor=(0.5, -0.04), columnspacing=2.4,
               handlelength=2.2)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    out = paths.figures / "ExtDataFig5.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


if __name__ == "__main__":
    main()
