"""Extended Data Figure 1: participants entering each analysis.

MAP counts come from results/participant_flow/counts.csv (computed from the data). The
NHANES box is not computed here: its counts belong to the NHANES analyses and are
passed in as NHANES_LINES.
Writes output/figures/ExtDataFig1.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd  # noqa: E402

from dlgait.config import load_paths  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

FONT = {"font.size": 7, "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"]}
COHORT, ANALYSIS, EDGE = "#e8eef4", "#ffffff", "#3f4a55"
NHANES_LINES = ["NHANES 2011–2014, external cohort",
                "7,451 adults aged 20 to 79 for the lifespan analyses",
                "4,157 aged 50 and over with mortality linkage, 722 deaths"]


def box(ax, x, y, lines, fill):
    return ax.text(x, y, "\n".join(lines), ha="center", va="top", fontsize=6.2,
                   linespacing=1.55, zorder=3,
                   bbox=dict(boxstyle="round,pad=0.45", facecolor=fill, edgecolor=EDGE,
                             linewidth=0.7))


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=5,
                                 linewidth=0.6, color=EDGE, shrinkA=1, shrinkB=3,
                                 zorder=1))


def columns(c):
    n = lambda k: f"{int(c[k]):,}"  # noqa: E731
    inc = lambda k: f"{n(k + '_n')} ({n(k + '_events')})"  # noqa: E731
    pct = 100 * c["sm_super"] / c["sm_participants"]
    return [
        ("Within-person aging", [
            f"{n('wp_excluded')} excluded, not scorable on", "all eight measures", "",
            f"{n('wp_participants')} participants",
            f"{n('wp_recordings')} recordings ({n('wp_modelled')} modelled)",
            f"{n('wp_2plus')} with ≥ 2 recordings", f"{n('wp_3plus')} with ≥ 3 recordings"]),
        ("All-cause mortality", [
            f"{n('mort_no_followup')} excluded, no follow-up time",
            f"{n('mort_not_scorable')} excluded, not scorable", "",
            f"{n('mort_participants')} participants", f"{n('mort_deaths')} deaths",
            f"mean follow-up {c['mort_mean_followup']:.1f} years"]),
        ("Incident outcomes", [
            "excluded if not free of the", "outcome at baseline", "",
            f"parkinsonism  {inc('parkinsonism_yn')}",
            f"mobility disability  {inc('mobility_disability_binary')}",
            f"cognitive impairment  {inc('cognitive_impairment')}"]),
        ("Super movers", [
            "restricted to age ≥ 80 and", "free of dementia", "",
            f"{n('sm_participants')} participants",
            f"{n('sm_super')} super movers ({pct:.1f}%)"]),
    ]


def main(paths=None):
    paths = paths or load_paths()
    c = pd.read_csv(paths.results / "participant_flow" / "counts.csv").set_index(
        "count")["value"].to_dict()
    with plt.rc_context(FONT):
        fig, ax = plt.subplots(figsize=(7.09, 3.1))
        ax.set_xlim(0, 1)
        ax.set_ylim(0.135, 1.02)
        ax.axis("off")
        box(ax, 0.5, 0.985, ["Rush Memory and Aging Project",
                             f"{int(c['cohort_participants']):,} participants with at "
                             "least one valid wrist recording",
                             f"{int(c['cohort_recordings']):,} recordings"], COHORT)
        for x, (title, lines) in zip([0.128, 0.376, 0.624, 0.872], columns(c)):
            ax.text(x, 0.685, title, ha="center", va="bottom", fontsize=6.6,
                    fontweight="bold", zorder=3)
            box(ax, x, 0.660, lines, ANALYSIS)
            arrow(ax, 0.5, 0.845, x, 0.715)
        box(ax, 0.5, 0.285, NHANES_LINES, COHORT)
        out = paths.figures / "ExtDataFig1.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=600, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"[figure] {out}")


if __name__ == "__main__":
    main()
