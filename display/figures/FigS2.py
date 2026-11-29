"""Supplementary Fig. 2: NHANES cross-sectional age trajectory of each measure's
steepest metric (ages 20-79), at Nature print size (180 mm wide, Arial 6-7 pt) as
rush_pipeline make_levels_paper_figs.make_exemplar_xsec_nhanes_fig (debbc20).
Reads results/within_person/nhanes_exemplar*.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dlgait import within_person as W
from dlgait.config import load_paths
from dlgait.plotting import COLORS, plt
from display.figures._spaghetti import PRINT_FS, PRINT_W_IN, paper_style, print_style, save

ORDER = ["L2", "L1", "L3", "L4", "L5", "PA", "MI"]   # drawn order (rush LEVEL_ORDER)


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "within_person"
    sel = pd.read_csv(res / "nhanes_exemplars.csv").set_index("measure")
    cur = pd.read_csv(res / "nhanes_exemplar_curves.csv")
    keys = [k for k in ORDER if k in sel.index]
    with plt.rc_context():
        paper_style()
        _figure(sel, cur, keys, paths)


def _figure(sel, cur, keys, paths):
    pooled = cur[cur["measure"].isin(keys)]["value"].to_numpy(float)
    ylo, yhi = float(np.nanmin(pooled)), float(np.nanmax(pooled))
    pad = 0.06 * (yhi - ylo) if yhi > ylo else 0.1
    ylo, yhi = ylo - pad, yhi + pad
    ncol = 3
    nrow = int(np.ceil(len(keys) / ncol))
    print_style()
    fig, axes = plt.subplots(nrow, ncol, figsize=(PRINT_W_IN, 1.75 * nrow),
                             squeeze=False, sharex=True, sharey=True)
    for i, k in enumerate(keys):
        ax = axes[i // ncol][i % ncol]
        d = cur[cur["measure"] == k]
        ax.axhline(0, color="#999999", lw=0.5, ls=(0, (4, 4)), zorder=0)
        ax.plot(d["age"], d["value"], color=COLORS[k], lw=1.6, solid_capstyle="round",
                zorder=4)
        ax.set_title("%s\n%s\n%+.2f SD by age %d"
                     % (W.TITLE[k], sel.loc[k, "label"], sel.loc[k, "net_change"],
                        int(sel.loc[k, "oldest_age"])), fontsize=PRINT_FS["title"], color="#222")
        ax.set_ylim(ylo, yhi)
        if i % ncol == 0:
            ax.set_ylabel("wrist metric, referenced to\nyoungest age (SD, higher = better)",
                          fontsize=PRINT_FS["label"])
        if i + ncol >= len(keys):
            ax.set_xlabel("age (years)", fontsize=PRINT_FS["label"])
            ax.tick_params(labelbottom=True)
        ax.spines[["top", "right"]].set_visible(False)
    for j in range(len(keys), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.tight_layout()
    out = paths.figures / "FigS2.png"
    save(fig, out)
    plt.close(fig)
    print(f"[fig] {out}")


if __name__ == "__main__":
    main()
