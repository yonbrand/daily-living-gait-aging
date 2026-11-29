"""Extended Data Figure 1: participants entering each analysis.

Two rows of three MAP analyses under one cohort box, as rush_pipeline
runs/longitudinal/aging_levels/make_fig_participant_flow.py (bd22cc2, 23_11): within-person
aging, cross-sectional first recording, clinic gait speed; mortality, incident outcomes,
super movers. MAP counts come from results/participant_flow/counts.csv; the NHANES box
from results/nhanes_decline_onset/level_age_trajectory.csv (ages 20-79) and
results/nhanes_mortality/aging_survival_levels.csv (50+, deaths), all computed from the
data. Writes output/figures/ExtDataFig1.png (600 dpi) and .pdf.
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


def box(ax, x, y, lines, fill):
    return ax.text(x, y, "\n".join(lines), ha="center", va="top", fontsize=6.2,
                   linespacing=1.55, zorder=3,
                   bbox=dict(boxstyle="round,pad=0.45", facecolor=fill, edgecolor=EDGE,
                             linewidth=0.7))


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=5,
                                 linewidth=0.6, color=EDGE, shrinkA=1, shrinkB=3,
                                 zorder=1))


def rows(c):
    n = lambda k: f"{int(c[k]):,}"  # noqa: E731
    inc = lambda k: f"{n(k + '_n')} ({n(k + '_events')})"  # noqa: E731
    pct = 100 * c["sm_super"] / c["sm_participants"]
    row1 = [
        ("Within-person aging", [
            f"{n('wp_excluded')} excluded, not scorable", "",
            f"{n('wp_participants')} participants",
            f"{n('wp_recordings')} recordings ({n('wp_modelled')} modelled)",
            f"{n('wp_2plus')} with ≥ 2 recordings", f"{n('wp_3plus')} with ≥ 3 recordings"]),
        ("Cross-sectional, first recording", [
            f"{n('xs_excluded')} excluded, not scorable", "",
            f"{n('xs_participants')} participants"]),
        ("Clinic gait speed", [
            f"{n('clinic_no_walk')} excluded, no 8-ft walk",
            f"{n('clinic_not_scorable')} excluded, not scorable", "",
            f"{n('clinic_participants')} participants"]),
    ]
    row2 = [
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
            f"{n('sm_super')} super movers ({pct:.1f}%)",
            f"{n('sm_scorable')} scorable"]),
    ]
    return row1, row2


def nhanes_lines(paths):
    onset = pd.read_csv(paths.results / "nhanes_decline_onset" / "level_age_trajectory.csv")
    mort = pd.read_csv(paths.results / "nhanes_mortality" / "aging_survival_levels.csv")
    if onset["n"].nunique() != 1 or mort["n"].nunique() != 1 or mort["deaths"].nunique() != 1:
        raise ValueError("NHANES samples differ across measures; one count per box expected")
    return ["NHANES 2011–2014, external cohort",
            f"{int(onset['n'].iloc[0]):,} adults aged 20 to 79 for the lifespan analyses",
            f"{int(mort['n'].iloc[0]):,} aged 50 and over with mortality linkage, "
            f"{int(mort['deaths'].iloc[0]):,} deaths"]


def main(paths=None):
    paths = paths or load_paths()
    c = pd.read_csv(paths.results / "participant_flow" / "counts.csv").set_index(
        "count")["value"].to_dict()
    row1, row2 = rows(c)
    with plt.rc_context(FONT):
        fig, ax = plt.subplots(figsize=(7.09, 4.6))
        ax.set_xlim(0, 1)
        ax.set_ylim(0.13, 1.02)
        ax.axis("off")
        box(ax, 0.5, 0.99, ["Rush Memory and Aging Project",
                            f"{int(c['cohort_participants']):,} participants with at "
                            "least one valid wrist recording",
                            f"{int(c['cohort_recordings']):,} recordings"], COHORT)
        # two buses, one per row, joined by a riser between the first two columns
        xs = [0.17, 0.5, 0.83]
        line = dict(color=EDGE, linewidth=0.6, zorder=1, solid_capstyle="butt")
        bus1, bus2, gap_x = 0.875, 0.545, 0.335
        ax.plot([0.5, 0.5], [0.895, bus1], **line)
        ax.plot([xs[0], xs[-1]], [bus1, bus1], **line)
        ax.plot([gap_x, gap_x], [bus1, bus2], **line)
        ax.plot([xs[0], xs[-1]], [bus2, bus2], **line)
        for row, y, bus in ((row1, 0.80, bus1), (row2, 0.47, bus2)):
            for x, (title, lines) in zip(xs, row):
                ax.text(x, y + 0.02, title, ha="center", va="bottom", fontsize=6.6,
                        fontweight="bold", zorder=3)
                box(ax, x, y, lines, ANALYSIS)
                arrow(ax, x, bus, x, y + 0.045)
        box(ax, 0.5, 0.235, nhanes_lines(paths), COHORT)
        out = paths.figures / "ExtDataFig1.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=600, bbox_inches="tight", facecolor="white")
        with plt.rc_context({"pdf.fonttype": 42}):      # editable text for the journal
            fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"[figure] {out}")


if __name__ == "__main__":
    main()
