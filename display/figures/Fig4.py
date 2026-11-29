"""Fig. 4: NHANES decline onset of the five gait facets and the DLGI across the adult
lifespan, drawn at Nature print size (180 mm, 3 x 2; the six-panel branch of
rush_pipeline external_validation/nhanes/level_age_trajectory.figure, 26_11b).

Each panel: covariate-adjusted scores (grey, display jitter), LOWESS trend, the
broken-stick fit and, where the onset is identified, the breakpoint with its bootstrap
95% CI. Breakpoints and CIs are read from
results/nhanes_decline_onset/level_age_trajectory.csv; the scatter and smooths are
recomputed from the scores (no participant-level data is written).
"""
from __future__ import annotations

import string
import textwrap

import numpy as np
import pandas as pd
from statsmodels.nonparametric.smoothers_lowess import lowess

from dlgait.config import load_paths
from dlgait.nhanes_analyses.onset import fit_segment, lifespan_scores, onset_points
from dlgait.plotting import COLORS, DPI, plt

NAMES = {"L1": "F2  gait bout characteristics", "L2": "F1  gait quantity",
         "L3": "F3  within-bout variability", "L4": "F4  bout-to-bout variability",
         "L5": "F5  distribution shape and day-to-day variability", "MI": "DLGI",
         "PA": "Physical activity", "SLEEP": "Sleep",
         "CIRC": "Circadian rest-activity rhythm", "GSI": "Global Sensor Index"}
PANEL_COLORS = dict(COLORS, MI="#333333", GSI="#666666")
PANELS = {"Fig4": ["L2", "L1", "L3", "L4", "L5", "MI"]}   # drawn order: gait quantity is F1
FS_N = dict(tick=6, label=7, title=7.5, letter=8.5, annot=6, legend=6.5)   # 6 or 10 panels
LW_N = dict(smooth=1.3, fit=0.9, knee=0.7, spine=0.6, pt=0.9)
FS_W = dict(tick=10, label=10, title=11, letter=13, annot=9.5, legend=10)
LW_W = dict(smooth=2.6, fit=1.6, knee=1.1, spine=0.8, pt=3.0)


def figure(points, table, keys, path, ylim_pct=(2, 98), jitter=0.4, seed=0):
    with plt.rc_context():
        _figure(points, table, keys, path, ylim_pct, jitter, seed)


def _figure(points, table, keys, path, ylim_pct, jitter, seed):
    nature = len(keys) in (6, 10)
    FS, LW = (FS_N, LW_N) if nature else (FS_W, LW_W)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FS["label"], "figure.dpi": DPI, "savefig.dpi": DPI,
        "axes.linewidth": LW["spine"], "xtick.labelsize": FS["tick"],
        "ytick.labelsize": FS["tick"], "xtick.major.width": LW["spine"],
        "ytick.major.width": LW["spine"], "xtick.major.size": 2.5 if nature else 3.5,
        "ytick.major.size": 2.5 if nature else 3.5})
    n = len(keys)
    ncol = 5 if n == 10 else (3 if n > 4 else min(3, n))
    nrow = int(np.ceil(n / ncol))
    # one y axis for all panels, from the pooled 2nd-98th percentiles
    pooled = np.concatenate([points[k][1] for k in keys])
    ylo, yhi = np.nanpercentile(pooled, list(ylim_pct))
    pad = 0.06 * (yhi - ylo)
    ylo, yhi = ylo - pad, yhi + pad
    rng = np.random.RandomState(seed)
    figsize = ((180 / 25.4, 3.75 if ncol == 5 else 4.4) if nature
               else (4.6 * ncol, 3.9 * nrow))
    fig, axes = plt.subplots(nrow, ncol, figsize=figsize,
                             squeeze=False, sharex=True, sharey=True)
    for i, key in enumerate(keys):
        age, y = points[key]
        fit = table.loc[key]
        ax = axes[i // ncol][i % ncol]
        color = PANEL_COLORS.get(key, "#1f77b4")
        ax.scatter(age + rng.uniform(-jitter, jitter, size=len(age)),
                   np.clip(y, ylo, yhi), s=LW["pt"], alpha=0.11, color="#a8a8a8",
                   linewidths=0, rasterized=True, zorder=1)
        sm_xy = lowess(y, age, frac=0.5, return_sorted=True)
        c = fit["breakpoint"]
        is_knee = fit["delta_aic"] >= 2 and bool(fit["onset_identified"])
        if is_knee:
            ax.axvspan(fit["bp_ci_lo"], fit["bp_ci_hi"], color=color, alpha=0.13, lw=0,
                       zorder=0)
            ax.axvline(c, color=color, lw=LW["knee"], alpha=0.85, zorder=2)
        xs = np.linspace(age.min(), age.max(), 200)
        r, _ = fit_segment(age, y, c)
        if r is not None:
            yhat = r.params[0] + r.params[1] * xs + r.params[2] * np.maximum(0, xs - c)
            ax.plot(xs, yhat, color="#222222", lw=LW["fit"], ls=(0, (5, 2)),
                    label="piecewise linear fit", zorder=4)
        ax.plot(sm_xy[:, 0], sm_xy[:, 1], color=color, lw=LW["smooth"],
                solid_capstyle="round", label="smoothed trend", zorder=3)
        name = NAMES[key]
        if nature:     # break_on_hyphens=False keeps "bout-to-bout" whole
            name = chr(10).join(textwrap.wrap(" ".join(name.split()), 20 if ncol == 5 else 34,
                                         break_on_hyphens=False))
        ax.set_title(name, fontsize=FS["title"], color="#222", pad=10 if nature else 14)
        if is_knee:
            ax.annotate(f"{c:.0f} y", xy=(c, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(0, 3), textcoords="offset points", ha="center",
                        va="bottom", fontsize=FS["annot"], color=color)
        else:
            ax.text(0.5, 0.055, "no identifiable onset\n"
                    f"(95% CI {fit['bp_ci_lo']:.0f}-{fit['bp_ci_hi']:.0f} y)",
                    transform=ax.transAxes, ha="center", va="bottom",
                    fontsize=FS["annot"], color="#666", style="italic")
        ax.text(-0.16 if nature else -0.02, 1.10, string.ascii_lowercase[i],
                transform=ax.transAxes, fontsize=FS["letter"], fontweight="bold",
                va="bottom", ha="left" if nature else "right", color="#222")
        ax.set_ylim(ylo, yhi)
        if nature:
            ax.set_xticks([20, 40, 60, 80])
            ax.set_yticks([-2, -1, 0, 1, 2])
        if i + ncol >= n:
            ax.set_xlabel("Age (years)", fontsize=FS["label"])
            ax.tick_params(labelbottom=True)
        if i % ncol == 0:
            ax.set_ylabel("Level score (SD)" if nature else "Level score (SD, higher = better)",
                          fontsize=FS["label"])
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    seen, handles, labels = set(), [], []
    for ax in axes.ravel()[:n]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in seen:
                seen.add(lab)
                handles.append(h)
                labels.append(lab)
    spare = axes.ravel()[n:]
    if len(spare):
        spare[0].legend(handles, labels, fontsize=FS["legend"], loc="center",
                        frameon=False, handlelength=2.6)
        fig.tight_layout(pad=0.6 if nature else 1.08)
    else:
        fig.legend(handles, labels, fontsize=FS["legend"], loc="lower center",
                   ncol=len(labels), frameon=False, handlelength=2.6,
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.075 if nature else 0.045, 1, 1),
                         pad=0.6 if nature else 1.08)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    with plt.rc_context({"pdf.fonttype": 42}):          # editable text for the journal
        fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[fig] {path}")


def main(paths=None):
    paths = paths or load_paths()
    table = pd.read_csv(paths.results / "nhanes_decline_onset"
                        / "level_age_trajectory.csv").set_index("level")
    points = onset_points(lifespan_scores(paths), paths)
    (paths.output / "figure_data").mkdir(parents=True, exist_ok=True)
    for slot, keys in PANELS.items():
        figure(points, table, keys, paths.figures / f"{slot}.png")
        table.loc[keys, ["breakpoint", "bp_ci_lo", "bp_ci_hi", "delta_aic",
                         "onset_identified"]].to_csv(paths.output / "figure_data"
                                                     / f"{slot}.csv")


if __name__ == "__main__":
    main()
