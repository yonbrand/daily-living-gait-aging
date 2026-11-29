"""Extended Data Fig. 2: correlations among the five gait facets, the DLGI and physical
activity in MAP and NHANES (ages 20-79), lower triangle, at Nature print size (180 mm
wide, Arial 6-7 pt). Mirrors rush_pipeline runs/longitudinal/aging_levels/_fig_dependency.py
(AGING_FIG_SCOPE=gait_pa, F1/F2 swap and F5 rename at display only).
Reads results/within_person/correlations_{map,nhanes}.csv."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

from dlgait.config import load_paths
from dlgait.plotting import DPI, plt
from display.labels import REPORTED_ORDER

# drawn names (rush _fig_dependency after the F1/F2 swap and the F5 rename)
NAMES = {"L2": "Gait quantity (F1)", "L1": "Gait bout characteristics (F2)",
         "L3": "Within-bout var. (F3)", "L4": "Bout-to-bout var. (F4)",
         "L5": "Dist. shape & day-to-day var. (F5)", "MI": "DLGI",
         "PA": "Physical activity"}


def _draw(ax, C, n_gait, n_dom_end, norm, cmap, ylabels=True):
    names = [NAMES[k] for k in C.index]
    M = C.values
    T = np.full((len(names) - 1, len(names) - 1), np.nan)
    for r in range(len(names) - 1):
        for c in range(r + 1):
            T[r, c] = M[r + 1, c]
    rows, cols = names[1:], names[:-1]
    im = ax.imshow(T, cmap=cmap, norm=norm)
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", lw=0.8)
    ax.tick_params(which="minor", length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(rows)))
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=6)
    ax.set_yticklabels(rows if ylabels else [""] * len(rows), fontsize=6)
    ax.tick_params(length=0)
    for r in range(len(rows)):
        for c in range(r + 1):
            red, g, b, _ = cmap(norm(T[r, c]))
            lum = 0.299 * red + 0.587 * g + 0.114 * b
            ax.text(c, r, f"{T[r, c]:.2f}", ha="center", va="center",
                    color="white" if lum < 0.55 else "#333", fontsize=6)
    # rules: gait block | physical activity; a dashed rule above a summary row only
    # when one follows the non-gait block (none in the manuscript's 7-measure matrix)
    ax.plot([-0.5, n_gait - 0.5], [n_gait - 1.5] * 2, color="#222", lw=0.8, zorder=4)
    ax.plot([n_gait - 0.5] * 2, [n_gait - 1.5, len(rows) - 0.5], color="#222", lw=0.8,
            zorder=4)
    if len(names) > n_dom_end:
        ax.plot([-0.5, len(cols) - 0.5], [n_dom_end - 1.5] * 2, color="#888", lw=0.6,
                ls=(0, (4, 3)), zorder=4)
    return im


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "within_person"
    Ca, Cb = (pd.read_csv(res / f"correlations_{c}.csv", index_col=0)
              .loc[REPORTED_ORDER, REPORTED_ORDER] for c in ("map", "nhanes"))
    n_gait = list(Ca.index).index("MI") + 1
    n_dom_end = len(Ca)
    plt.rcParams.update({"font.size": 6.5, "savefig.dpi": 300, "font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})
    stack = [np.abs(C.values[np.tril_indices(len(C), -1)]) for C in (Ca, Cb)]
    vmax = max(0.05, np.ceil(np.nanmax(np.concatenate(stack)) * 20) / 20)
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad("white")
    norm = matplotlib.colors.Normalize(vmin=-vmax, vmax=vmax)
    k = len(Ca) - 1
    w_old, h_old = 0.82 * k * 2 + 3.0, 0.72 * k + 3.0      # keeps the cells square
    fig, axes = plt.subplots(1, 2, squeeze=False,
                             figsize=(180 / 25.4, 180 / 25.4 * h_old / w_old))
    _draw(axes[0][0], Ca, n_gait, n_dom_end, norm, cmap)
    axes[0][0].set_title("a  Rush MAP", fontsize=7, pad=4, loc="left")
    im = _draw(axes[0][1], Cb, n_gait, n_dom_end, norm, cmap, ylabels=False)
    axes[0][1].set_title("b  NHANES", fontsize=7, pad=4, loc="left")
    ticks = np.arange(0, vmax + 1e-9, 0.2)
    cax = axes[0][1].inset_axes([0.74, 0.56, 0.028, 0.38])
    cb = fig.colorbar(im, cax=cax, ticks=ticks)
    cb.set_label("Correlation", fontsize=6, labelpad=3)
    cb.ax.set_yticklabels([f"{t:.1f}" for t in ticks], fontsize=6)
    cb.ax.tick_params(length=2, width=0.5, pad=1.5, color="#666")
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor("#666")
    fig.tight_layout()
    out = paths.figures / "ExtDataFig2.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=DPI)
    with plt.rc_context({"pdf.fonttype": 42}):          # editable text for the journal
        fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out}")


if __name__ == "__main__":
    main()
