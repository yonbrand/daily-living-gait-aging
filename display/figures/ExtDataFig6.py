"""Extended Data Figure 6: trajectories of super movers and their age peers.

One panel per wrist score: participants with two or more visits from the qualifying
visit onward (super movers in colour, peers grey), each group's model-implied mean
trajectory, and the difference at the qualifying visit ('intercept') and in annual
change ('slope') with significance markers.
Reads results/supermovers; writes output/figures/ExtDataFig6.png and
output/figure_data/ExtDataFig6.csv (the per-panel estimates and the mean lines).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dlgait.config import load_paths  # noqa: E402
from dlgait.plotting import COLORS  # noqa: E402
from dlgait.supermovers import FIG_ORDER  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

COLOR = {**{k: COLORS[k] for k in ["L1", "L2", "L3", "L4", "L5", "PA", "SLEEP", "CIRC"]},
         "MI": "#882255", "GSI": "#117744"}   # not grey: grey marks the age peers
TITLE = {"L1": "F2\ngait bout characteristics", "L2": "F1\ngait quantity",
         "L3": "F3\nwithin-bout variability", "L4": "F4\nbout-to-bout variability",
         "L5": "F5 distribution shape\nand day-to-day variability",
         "PA": "Physical activity\n ", "SLEEP": "Sleep\n ",
         "CIRC": "Circadian\nrest-activity rhythm", "MI": "DLGI\n ",
         "GSI": "Global Sensor Index\n "}
FONTS = {"font.family": "sans-serif",
         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 7, "axes.titlesize": 6.5, "axes.labelsize": 7,
         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
         "figure.dpi": 150}   # the manuscript image was drawn at this figure dpi
# 175 x 107 mm once bbox_inches="tight" adds the outer labels (rush 419b965)
FIGSIZE = (6.75, 4.1)
NCOL = 5


def _stars(p):
    if not np.isfinite(p):
        return " n/a"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " ns"


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "supermovers"
    traj = pd.read_csv(res / "trajectories.csv")
    lines = pd.read_csv(res / "lines.csv")
    sl = pd.read_csv(res / "slopes.csv").set_index("key")
    counts = traj.groupby("participant").size()
    longit = traj[traj["participant"].map(counts) >= 2]
    xmax = float(np.nanpercentile(traj["t_study"], 97.5)) + 0.4
    with plt.rc_context(FONTS):
        fig, axes = plt.subplots(int(np.ceil(len(FIG_ORDER) / NCOL)), NCOL,
                                 figsize=FIGSIZE, sharex=True, sharey=True)
        axes = np.atleast_1d(axes).ravel()
        for i, (ax, key) in enumerate(zip(axes, FIG_ORDER)):
            col, c = f"pc_{key}", COLOR[key]
            for _, g in longit.groupby("participant"):
                g = g.sort_values("t_study")
                sup = bool(g["super"].iloc[0])
                ax.plot(g["t_study"], g[col], color=c if sup else "0.80",
                        lw=0.4 if sup else 0.3, alpha=0.40 if sup else 0.20,
                        zorder=3 if sup else 2)
            for grp, lc, z in [("peer", "0.15", 4), ("super", c, 5)]:
                ln = lines[(lines.key == key) & (lines.group == grp)]
                ax.plot(ln["t"], ln["score"], color=lc, lw=1.9, zorder=z,
                        solid_capstyle="round")
            ax.set_title(TITLE[key], loc="left", pad=3)
            ax.annotate(chr(ord("a") + i), xy=(0.0, 1.0), xycoords="axes fraction",
                        xytext=(-24, 20), textcoords="offset points", fontsize=8,
                        fontweight="bold", va="top", ha="left")
            r = sl.loc[key]
            ax.text(0.97, 0.97, f"intercept {r['entry_diff']:+.2f}{_stars(r['entry_p'])}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6, color="0.15")
            ax.text(0.97, 0.86,
                    f"slope {r['entry_slope_diff']:+.2f}{_stars(r['entry_slope_p'])}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6, color="0.15")
            ax.set_xlim(-0.25, xmax)
            ax.set_ylim(-3.6, 3.4)
            ax.set_yticks([-3, -2, -1, 0, 1, 2, 3])
            ax.spines[["top", "right"]].set_visible(False)
        for ax in axes[len(FIG_ORDER):]:
            ax.set_visible(False)
        for i in range(0, len(FIG_ORDER), NCOL):
            axes[i].set_ylabel("Score (SD)")
        fig.tight_layout(pad=0.55, rect=(0, 0.055, 1, 1))
        fig.supxlabel("Years since qualifying visit", fontsize=7, y=0.012)
        out = paths.figures / "ExtDataFig6.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=600, bbox_inches="tight")
        with plt.rc_context({"pdf.fonttype": 42}):      # editable text for the journal
            fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
    (paths.output / "figure_data").mkdir(parents=True, exist_ok=True)
    sl.reset_index().merge(lines, on="key").to_csv(
        paths.output / "figure_data" / "ExtDataFig6.csv", index=False)
    print(f"[figure] {out}")


if __name__ == "__main__":
    main()
