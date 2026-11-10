"""Fig. 1 (the five facets) and Supplementary Fig. S1 (the three non-gait measures):
feature families, PCA, and the PC1 variance share in MAP (solid) and NHANES (hatched).

Reads results/within_person/facet_variance.csv (level, n_features, pc1_var),
results/within_person/domain_variance.csv (domain, n_features, pc1_var_rush,
pc1_var_nhanes) and the NHANES facet congruence table: results/nhanes_facets/
level_congruence.csv (columns level, pc1_var_nhanes; NHANES aged 65+) when present,
else results/within_person/level_congruence.csv.
"""
from __future__ import annotations

import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.transforms import Bbox

from dlgait.config import load_paths
from dlgait.facets import DOMAINS, FACETS
from dlgait.plotting import COLORS, DPI, plt

SHORT = {"L1": "Performance", "L2": "Gait quantity", "L3": "Within-bout variability",
         "L4": "Bout-to-bout variability", "L5": "Distributional structure\nand stability",
         "PA": "Physical activity", "SLEEP": "Sleep", "CIRC": "Circadian rhythm"}
DESC = {
    "L1": "Gait speed, cadence, stride length,\nregularity and arm-swing amplitude",
    "L2": "Step count, walking duration, and\nthe number and length of bouts",
    "L3": "Within-bout variability of gait\nquality across consecutive strides",
    "L4": "Between-bout variability of gait\nquality across the day",
    "L5": "Distributional shape and day-to-day\nstability of daily gait",
    "PA": "Magnitude of total daily physical\nactivity across recording days",
    "SLEEP": "Sleep duration, efficiency, fragmentation\nand night-to-night regularity",
    "CIRC": "Rest-activity rhythm amplitude,\nstability and fragmentation",
}
CODE = {"L1": "F1", "L2": "F2", "L3": "F3", "L4": "F4", "L5": "F5"}
TITLE = {"Fig1": "Five facets of daily-living gait",
         "FigS1": "Non-gait wrist measures from the same recordings"}


def _text_on(color):
    r, g, b = to_rgb(color)
    return "#1a1a1a" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.6 else "white"


def _bar(ax, x0, yc, w, h, frac, color, solid):
    ax.add_patch(Rectangle((x0, yc - h / 2), w, h, facecolor="#ececec",
                           edgecolor="#cccccc", linewidth=0.7, zorder=1))
    if solid:
        ax.add_patch(Rectangle((x0, yc - h / 2), w * frac, h, facecolor=color,
                               edgecolor="none", zorder=2))
    else:
        ax.add_patch(Rectangle((x0, yc - h / 2), w * frac, h, facecolor="white",
                               edgecolor=color, linewidth=0.9, hatch="////", zorder=2))
    ax.text(x0 + w * frac + 0.006, yc, f"{frac * 100:.0f}%", ha="left", va="center",
            fontsize=9.5, fontweight="bold" if solid else "normal", color=color, zorder=3)


def _row(ax, k, yc, card_h, nfeat, frac, frac_nh, domain):
    tag_x0, tag_w, feat_x0, pca_x, bar_x0, bar_w = 0.04, 0.16, 0.225, 0.605, 0.68, 0.27
    color = COLORS[k]
    y0 = yc - card_h / 2
    ax.add_patch(FancyBboxPatch((tag_x0, y0), 0.965 - tag_x0, card_h,
                                boxstyle="round,pad=0.006,rounding_size=0.012",
                                linewidth=0, edgecolor="none", facecolor=color,
                                alpha=0.07, zorder=0))
    ax.add_patch(FancyBboxPatch((tag_x0, y0), tag_w, card_h,
                                boxstyle="round,pad=0.004,rounding_size=0.012",
                                linewidth=0, facecolor=color, alpha=0.95, zorder=1))
    tcol = _text_on(color)
    xc = tag_x0 + tag_w / 2
    if domain:
        ax.text(xc, yc + card_h * 0.10, SHORT[k], ha="center", va="center",
                fontsize=13.5, fontweight="bold", color=tcol, zorder=2, linespacing=1.25)
    else:
        ax.text(xc, yc + card_h * 0.30, CODE[k], ha="center", va="center", fontsize=23,
                fontweight="bold", color=tcol, zorder=2)
        ax.text(xc, yc - card_h * 0.12, SHORT[k], ha="center", va="center",
                fontsize=10.5, color=tcol, zorder=2, linespacing=1.0)
    ax.text(xc, yc - card_h * 0.38, f"{nfeat} features", ha="center", va="center",
            fontsize=8.5, color=tcol, alpha=0.85, zorder=2, style="italic")
    ax.text(feat_x0, yc, DESC[k], ha="left", va="center", fontsize=9.6, color="#222",
            zorder=2, linespacing=1.5)
    ax.add_patch(FancyArrowPatch((pca_x - 0.028, yc), (pca_x + 0.028, yc),
                                 arrowstyle="-|>", mutation_scale=18, linewidth=2.2,
                                 color="#999", zorder=2))
    if frac_nh is None:
        _bar(ax, bar_x0, yc, bar_w, card_h * 0.53, frac, color, True)
    else:
        _bar(ax, bar_x0, yc + card_h * 0.145, bar_w, card_h * 0.22, frac, color, True)
        _bar(ax, bar_x0, yc - card_h * 0.145, bar_w, card_h * 0.22, frac_nh, color, False)


def draw(slot, gait, domains, nfeat, var, var_nh, out):
    rows = gait + domains
    plt.rcParams.update({"font.size": 11})
    ROW_IN, CARD_IN, HEADER_IN, BOTTOM_IN = 1.21, 1.008, 1.62, 0.28
    GAP_IN = 0.62 if len(rows) > len(gait) else 0.0
    h_in = HEADER_IN + len(rows) * ROW_IN + GAP_IN + BOTTOM_IN
    fig = plt.figure(figsize=(13.5, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.967, TITLE[slot], ha="center", va="center", fontsize=19,
            fontweight="bold")
    tag_x0, tag_w, feat_x0, pca_x, bar_x0, bar_w = 0.04, 0.16, 0.225, 0.605, 0.68, 0.27
    head = dict(fontsize=9, color="#999", fontweight="bold")
    ax.text(tag_x0 + tag_w / 2, 0.886, "FACET" if gait else "MEASURE", ha="center", **head)
    ax.text(feat_x0, 0.886, "SELECT FEATURES", ha="left", **head)
    ax.text(pca_x, 0.886, "PCA", ha="center", **head)
    ax.text(bar_x0 + bar_w / 2, 0.886, "PC1 — VARIANCE CAPTURED", ha="center", **head)
    if var_nh:
        lg_y, sw, sh = 0.872, 0.017, 0.013
        ax.add_patch(Rectangle((bar_x0, lg_y - sh / 2), sw, sh, facecolor="#555",
                               edgecolor="none", zorder=3))
        ax.text(bar_x0 + sw + 0.005, lg_y, "MAP", ha="left", va="center", fontsize=8.5,
                color="#555", fontweight="bold")
        lx2 = bar_x0 + 0.085
        ax.add_patch(Rectangle((lx2, lg_y - sh / 2), sw, sh, facecolor="white",
                               edgecolor="#555", linewidth=0.9, hatch="////", zorder=3))
        ax.text(lx2 + sw + 0.005, lg_y, "NHANES", ha="left", va="center", fontsize=8.5,
                color="#555", fontweight="bold")
    top = 1.0 - HEADER_IN / h_in
    step, card_h, split_gap = ROW_IN / h_in, CARD_IN / h_in, GAP_IN / h_in
    for i, k in enumerate(rows):
        extra = split_gap if i >= len(gait) else 0.0
        yc = top - i * step - card_h / 2 - extra
        if i == len(gait) and len(rows) > len(gait):
            yr = yc + card_h / 2 + GAP_IN * 0.45 / h_in
            ax.plot([tag_x0, 0.965], [yr, yr], color="#bbbbbb", lw=1.2, zorder=1)
            ax.text(tag_x0, yr + 0.007, "NON-GAIT DOMAINS", ha="left", va="bottom",
                    fontsize=9, color="#999", fontweight="bold")
        _row(ax, k, yc, card_h, nfeat[k], var[k], var_nh.get(k), k in domains)
    y_bottom = top - len(rows) * step - split_gap
    crop = Bbox.from_extents(0.0, max(0.0, y_bottom * h_in - 0.10), 13.5, h_in)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches=crop, pad_inches=0.05)
    plt.close(fig)
    print(f"[fig] {out}")


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "within_person"
    fv = pd.read_csv(res / "facet_variance.csv").set_index("level")
    dv = pd.read_csv(res / "domain_variance.csv").set_index("domain")
    cong = paths.results / "nhanes_facets" / "level_congruence.csv"
    if not cong.exists():
        cong = res / "level_congruence.csv"
    cv = pd.read_csv(cong).set_index("level")["pc1_var_nhanes"].dropna()
    nfeat = {**fv["n_features"].astype(int).to_dict(),
             **dv["n_features"].astype(int).to_dict()}
    var = {**fv["pc1_var"].to_dict(), **dv["pc1_var_rush"].to_dict()}
    var_nh = {**cv.to_dict(), **dv["pc1_var_nhanes"].dropna().to_dict()}
    draw("Fig1", list(FACETS), [], nfeat, var, var_nh, paths.figures / "Fig1.png")
    draw("FigS1", [], list(DOMAINS), nfeat, var, var_nh, paths.figures / "FigS1.png")


if __name__ == "__main__":
    main()
