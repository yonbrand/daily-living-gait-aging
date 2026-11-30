"""Supplementary Fig. 1: Spearman correlations of each participant's within-person
rate of change with age at the first recording, sex and education.
Reads results/within_person/slope_correlates.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dlgait import within_person as W
from dlgait.config import load_paths
from dlgait.plotting import DPI, plt

FIG_COLS = ["age", "sex (male)", "education"]
# drawn order (rush _fig_slope_correlates PLOT_KEYS): gait quantity first
ROWS = ["L2", "L1", "L3", "L4", "L5", "PA", "MI"]


def main(paths=None):
    paths = paths or load_paths()
    t = pd.read_csv(paths.results / "within_person" / "slope_correlates.csv")
    R = t.pivot(index="measure", columns="correlate", values="rho").loc[ROWS, FIG_COLS]
    P = t.pivot(index="measure", columns="correlate", values="p").loc[ROWS, FIG_COLS]
    R, P = R.to_numpy(float), P.to_numpy(float)
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})
    vmax = float(np.nanmax(np.abs(R))) or 0.1
    fig, ax = plt.subplots(figsize=(5.9, 4.6))
    im = ax.imshow(R, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(FIG_COLS)))
    ax.set_xticklabels(FIG_COLS, fontsize=10)
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([W.TITLE[k] for k in ROWS], fontsize=9.5)
    ax.axhline(4.5, color="#222", lw=1.4)
    ax.axhline(ROWS.index("MI") - 0.5, color="#888", lw=1.0, ls=(0, (4, 3)))
    for i in range(len(ROWS)):
        for j in range(len(FIG_COLS)):
            star = "*" if P[i, j] < 0.05 else ""
            ax.text(j, i, f"{R[i, j]:+.2f}{star}", ha="center", va="center",
                    color="white" if abs(R[i, j]) > 0.6 * vmax else "#222", fontsize=10)
    ax.set_title("Correlates of the within-person decline rate", fontsize=11, pad=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cb.set_label("Spearman rho", fontsize=9.5)
    cb.ax.tick_params(labelsize=9)
    fig.tight_layout()
    out = paths.figures / "FigS1.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    with plt.rc_context({"pdf.fonttype": 42}):          # editable text for the journal
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


if __name__ == "__main__":
    main()
