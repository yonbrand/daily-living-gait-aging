"""Extended Data Fig. 2: correlations among the facets, the DLGI, the non-gait measures
and the GSI in MAP and NHANES (ages 20-79), lower triangle.
Reads results/within_person/correlations_{map,nhanes}.csv."""
from __future__ import annotations

import matplotlib
import numpy as np
import pandas as pd

from dlgait import within_person as W
from dlgait.config import load_paths
from dlgait.plotting import DPI, plt


def _draw(ax, C, n_gait, n_dom_end, norm, cmap, ylabels=True):
    names = [W.DEP_NAMES[k] for k in C.index]
    M = C.values
    T = np.full((len(names) - 1, len(names) - 1), np.nan)
    for r in range(len(names) - 1):
        for c in range(r + 1):
            T[r, c] = M[r + 1, c]
    rows, cols = names[1:], names[:-1]
    im = ax.imshow(T, cmap=cmap, norm=norm)
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.4)
    ax.tick_params(which="minor", length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(rows)))
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=9.5)
    ax.set_yticklabels(rows if ylabels else [""] * len(rows), fontsize=9.5)
    ax.tick_params(length=0)
    for r in range(len(rows)):
        for c in range(r + 1):
            red, g, b, _ = cmap(norm(T[r, c]))
            lum = 0.299 * red + 0.587 * g + 0.114 * b
            ax.text(c, r, f"{T[r, c]:.2f}", ha="center", va="center",
                    color="white" if lum < 0.55 else "#333", fontsize=9.5)
    # rules: gait block | non-gait measures, and the GSI row
    ax.plot([-0.5, n_gait - 0.5], [n_gait - 1.5] * 2, color="#222", lw=1.4, zorder=4)
    ax.plot([n_gait - 0.5] * 2, [n_gait - 1.5, len(rows) - 0.5], color="#222", lw=1.4,
            zorder=4)
    ax.plot([-0.5, len(cols) - 0.5], [n_dom_end - 1.5] * 2, color="#888", lw=1.0,
            ls=(0, (4, 3)), zorder=4)
    return im


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "within_person"
    Ca = pd.read_csv(res / "correlations_map.csv", index_col=0)
    Cb = pd.read_csv(res / "correlations_nhanes.csv", index_col=0)
    n_gait = list(Ca.index).index("MI") + 1
    n_dom_end = list(Ca.index).index("GSI")
    plt.rcParams.update({"font.size": 11, "savefig.dpi": 300})
    stack = [np.abs(C.values[np.tril_indices(len(C), -1)]) for C in (Ca, Cb)]
    vmax = max(0.05, np.ceil(np.nanmax(np.concatenate(stack)) * 20) / 20)
    cmap = matplotlib.colormaps["RdBu_r"].copy()
    cmap.set_bad("white")
    norm = matplotlib.colors.Normalize(vmin=-vmax, vmax=vmax)
    k = len(Ca) - 1
    fig, axes = plt.subplots(1, 2, squeeze=False,
                             figsize=(0.82 * k * 2 + 3.0, 0.72 * k + 3.0))
    _draw(axes[0][0], Ca, n_gait, n_dom_end, norm, cmap)
    axes[0][0].set_title("a  Rush MAP", fontsize=11, pad=8, loc="left")
    im = _draw(axes[0][1], Cb, n_gait, n_dom_end, norm, cmap, ylabels=False)
    axes[0][1].set_title("b  NHANES", fontsize=11, pad=8, loc="left")
    ticks = np.arange(0, vmax + 1e-9, 0.2)
    cax = axes[0][1].inset_axes([0.74, 0.56, 0.028, 0.38])
    cb = fig.colorbar(im, cax=cax, ticks=ticks)
    cb.set_label("Correlation", fontsize=10, labelpad=6)
    cb.ax.set_yticklabels([f"{t:.1f}" for t in ticks], fontsize=9)
    cb.ax.tick_params(length=2.5, width=0.6, pad=2, color="#666")
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor("#666")
    fig.tight_layout()
    out = paths.figures / "ExtDataFig2.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    print(f"[fig] {out}")


if __name__ == "__main__":
    main()
