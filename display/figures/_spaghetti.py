"""Within-person spaghetti panels shared by Fig. 2 and Extended Data Fig. 4.

Extended Data Fig. 4 (exemplar=True) is drawn at Nature print size (180 mm wide, Arial
6-7 pt) as rush_pipeline make_levels_paper_figs.make_exemplar_prospective_fig (debbc20);
Fig. 2 (six panels) is drawn on the 180 mm measure as rush make_prospective_fig's
Nature branch (3 x 2, titles wrapped at 34 characters). Panels are drawn in the order
of `panels`.
"""
from __future__ import annotations

import textwrap

import numpy as np
import pandas as pd

from dlgait import within_person as W
from dlgait.columns import ID_COL
from dlgait.plotting import COLORS, DPI, plt


PRINT_W_IN = 180 / 25.4
PRINT_FS = dict(title=6.5, label=6.5, tick=6, letter=8, legend=6)


def paper_style():
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "font.size": 12, "figure.dpi": 300, "savefig.dpi": 300})


def print_style():
    """paper_style plus the print-size ticks and line widths (call inside rc_context)."""
    paper_style()
    plt.rcParams.update({"xtick.labelsize": PRINT_FS["tick"],
                         "ytick.labelsize": PRINT_FS["tick"], "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def save(fig, out_path):
    """PNG at the figure dpi plus a PDF with editable text."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")


def common_frame(paths):
    """The scored common sample every within-person panel is fit on."""
    return W.common_sample(W.score_map(W.load_map(paths)))


def draw(df, panels, slopes, out_path, subtitles=None, exemplar=False):
    """One panel per measure: 70 gray participant trajectories referenced to entry and
    the mixed-model line slope * years. `panels` maps key -> score column; `slopes`
    maps key -> dict(within_slope, ci_lo, ci_hi)."""
    with plt.rc_context():
        _draw(df, panels, slopes, out_path, subtitles, exemplar)


def _draw(df, panels, slopes, out_path, subtitles, exemplar):
    nature = False
    if exemplar:
        print_style()
        z = dict(spag=0.4, zero=0.5, line=1.6, title=PRINT_FS["title"],
                 ylab=PRINT_FS["label"], xlab=PRINT_FS["label"])
    else:
        paper_style()
        nature = len(panels) in (6, 10)
        if nature:
            plt.rcParams.update({"xtick.labelsize": 6, "ytick.labelsize": 6,
                                 "axes.linewidth": 0.6})
            z = dict(spag=0.35, zero=0.5, line=1.5, title=7.5, ylab=7, xlab=7)
        else:
            z = dict(spag=0.7, zero=0.8, line=3.6, title=11.5, ylab=11, xlab=11)
    xmax = float(np.ceil(df["_years_in_study"].quantile(0.99)))
    show = W.spaghetti_ids(df)
    cser = {k: W.centred_trajectories(df, c) for k, c in panels.items()}
    keys = [k for k in panels if cser[k] is not None]
    pooled = np.concatenate([cser[k].loc[cser[k]["_yr"] <= xmax, "_cz"].values
                             for k in keys])
    ylo, yhi = np.nanpercentile(pooled, [1, 99])
    pad = 0.05 * (yhi - ylo)
    ylo, yhi = ylo - pad, yhi + pad
    if exemplar:
        ncol = 2 if len(keys) > 6 and len(keys) % 2 == 0 else 3
        nrow = int(np.ceil(len(keys) / ncol))
        figsize = (PRINT_W_IN, 1.75 * nrow)
    else:
        ncol = 5 if len(keys) == 10 else 3
        nrow = int(np.ceil(len(keys) / ncol))
        figsize = ((180 / 25.4, 4.3 if ncol == 5 else 4.6) if nature
                   else (5.6 * ncol, 4.4 * nrow))
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize,
                             squeeze=False, sharex=True, sharey=True)
    for i, k in enumerate(keys):
        ax = axes[i // ncol][i % ncol]
        t = cser[k]
        for _, g in t[t[ID_COL].isin(show)].groupby(ID_COL):
            g = g.sort_values("_yr")
            if len(g) >= 2:
                ax.plot(g["_yr"], g["_cz"].clip(ylo, yhi), color="#cccccc", alpha=0.55,
                        lw=z["spag"], zorder=1)
        ax.axhline(0, color="#999999", lw=z["zero"], ls=(0, (4, 4)), zorder=0)
        r = slopes[k]
        tt = np.linspace(0, xmax, 50)
        ax.plot(tt, r["within_slope"] * tt, color=COLORS[k], lw=z["line"],
                solid_capstyle="round", zorder=4)
        stat = (f"{r['within_slope']:+.3f} SD/yr" + ("\n" if nature else " ")
                + f"({r['ci_lo']:+.3f}, {r['ci_hi']:+.3f})")
        if nature:     # a 57 mm panel holds about 34 characters at 7.5 pt
            head = "\n".join(textwrap.wrap(" ".join(W.TITLE[k].split()),
                                           22 if ncol == 5 else 34,
                                           break_on_hyphens=False))
        else:
            head = W.TITLE[k] + ("\n" + subtitles[k] if subtitles else "")
        ax.set_title(f"{head}\n{stat}", fontsize=z["title"], color="#222",
                     pad=None if exemplar else (4 if nature else 6))
        ax.set_xlim(0, xmax)
        ax.set_ylim(ylo, yhi)
        if i % ncol == 0:
            ax.set_ylabel("Change from entry (SD)" if nature else
                          "within-person change from entry\n"
                          "(baseline-SD units, higher = better)",
                          fontsize=z["ylab"])
        if i + ncol >= len(keys):
            ax.set_xlabel("Years in the study" if nature else "years in the study",
                          fontsize=z["xlab"])
            ax.tick_params(labelbottom=True)
        ax.spines[["top", "right"]].set_visible(False)
    for j in range(len(keys), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.tight_layout(pad=0.5 if nature else 1.08)
    if exemplar or nature:
        save(fig, out_path)
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {out_path}")


def slope_dict(csv):
    t = pd.read_csv(csv).set_index("measure")
    return {k: t.loc[k].to_dict() for k in t.index}
