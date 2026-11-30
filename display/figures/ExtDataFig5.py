"""Extended Data Fig. 5: cross-sectional age gradients of every measure in NHANES
(ages 65-79, scores fitted on ages 65+) and MAP (first recordings), at Nature print size
(180 mm wide, Arial 6-7 pt) as rush_pipeline make_levels_paper_figs.make_xsec_fig
(debbc20). Reads results/within_person/xsec_curves.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from dlgait import within_person as W
from dlgait.config import load_paths
from dlgait.plotting import COLORS, plt
from display.figures._spaghetti import PRINT_FS, PRINT_W_IN, print_style, save

# drawn order and legend order (rush LEVEL_ORDER, gait_pa)
ORDER = ["L2", "L1", "L3", "L4", "L5", "PA", "MI"]

STYLE = {"L1": ("-", "o"), "L2": ((0, (5, 1)), "s"), "L3": ((0, (3, 1, 1, 1)), "^"),
         "L4": ((0, (1, 1)), "D"), "L5": ((0, (3, 1, 1, 1, 1, 1)), "v"),
         "MI": ("-", None), "GSI": ("-", None), "PA": ((0, (6, 2, 1, 2)), "P"),
         "SLEEP": ((0, (2, 2)), "X"), "CIRC": ((0, (7, 3)), "*")}


def _panel(ax, cur, letter, title):
    for k in ORDER:
        d = cur[cur["measure"] == k]
        if d.empty:
            continue
        x, y = d["age"].to_numpy(), d["value"].to_numpy()
        ls, mk = STYLE[k]
        ax.plot(x, y, color=COLORS[k], ls=ls, lw=2.0 if k == "MI" else 1.2, marker=mk,
                markevery=max(1, len(x) // 6), markersize=3, markeredgecolor="white",
                markeredgewidth=0.6, zorder=5 if k == "MI" else 3,
                solid_capstyle="round", dash_capstyle="round")
    ax.axhline(0, color="#999999", lw=0.5, ls=(0, (4, 4)), zorder=0)
    ax.set_xlabel("age (years)", fontsize=PRINT_FS["label"])
    ax.set_title(title, fontsize=PRINT_FS["title"], pad=4)
    ax.annotate(letter, xy=(0.0, 1.0), xycoords="axes fraction", xytext=(-26, 10),
                textcoords="offset points", fontsize=PRINT_FS["letter"], fontweight="bold",
                va="top", ha="left")
    ax.spines[["top", "right"]].set_visible(False)


def main(paths=None):
    paths = paths or load_paths()
    cur = pd.read_csv(paths.results / "within_person" / "xsec_curves.csv")
    with plt.rc_context():
        print_style()
        _figure(cur, paths)


def _figure(cur, paths):
    fig, axes = plt.subplots(1, 2, figsize=(PRINT_W_IN, 3.4), sharey=True)
    _panel(axes[0], cur[cur["cohort"] == "NHANES"], "a", "NHANES  cross-sectional")
    _panel(axes[1], cur[cur["cohort"] == "MAP"], "b", "RUSH  cross-sectional")
    ys = cur["value"].to_numpy()
    lo = float(np.floor(min(ys.min(), 0) * 2) / 2) - 0.1
    hi = float(np.ceil(max(ys.max(), 0) * 2) / 2) + 0.1
    axes[0].set_ylim(lo, hi)
    axes[0].set_ylabel("mobility level, referenced to youngest age\n"
                       "(SD units, higher = better)", fontsize=PRINT_FS["label"])
    handles = [Line2D([0], [0], color=COLORS[k], ls=STYLE[k][0],
                      lw=2.0 if k == "MI" else 1.2, marker=STYLE[k][1], markersize=3,
                      markeredgecolor="white", markeredgewidth=0.5, label=W.TITLE[k])
               for k in ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               fontsize=PRINT_FS["legend"], bbox_to_anchor=(0.5, -0.01), columnspacing=1.6,
               handlelength=2.2)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    out = paths.figures / "ExtDataFig5.png"
    save(fig, out)
    plt.close(fig)
    print(f"[fig] {out}")


if __name__ == "__main__":
    main()
