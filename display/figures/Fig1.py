"""Figure 1: from one wrist recording to the Daily-Living Gait Index.

  a  one day of wrist acceleration (total movement)
  b  the walking bouts detected that day (gait quantity, F1)
  c  one bout at 30 Hz with its 10 s windows and their outputs (F2)
  d  the same participant at three time scales of variation: within a bout (F3),
     between bouts (F4), across days (F5)
  e  the metrics -> five facets -> PC1 score each -> DLGI, with the variance each first
     component captures in MAP and in NHANES aged 65+

Ports rush_pipeline runs/figures/fig1_dlgi_pipeline.py at Nature print size (180 x 183 mm,
Arial 6-8 pt). Panels a-d draw the recording named by the gitignored config key
map.fig1_recording (see display/figures/_recording.py); panel e reads
results/nhanes_structure/level_congruence_65.csv and dlgi_variance.csv (the numbers of
Supplementary Table 2) and results/within_person/facet_variance.csv (feature counts).
Writes output/figures/Fig1.png (600 dpi) and Fig1.pdf.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.dates as mdates  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import ConnectionPatch, FancyBboxPatch, Rectangle  # noqa: E402

from dlgait.config import load_paths  # noqa: E402
from dlgait.plotting import COLORS, plt  # noqa: E402
from display.figures import _recording as R  # noqa: E402
from display.labels import FACET_ORDER, FNUM  # noqa: E402

NAME = {"L1": "Gait bout characteristics", "L2": "Gait quantity",
        "L3": "Within-bout variability", "L4": "Bout-to-bout variability",
        "L5": "Distribution shape and\nday-to-day variability"}
DESC = {"L1": "{n} metrics: speed, cadence, stride length,\nregularity, arm swing, entropy, dominant\nfrequency (median, 10th, 90th pct)",
        "L2": "{n} metrics: daily walking time, steps\nand bouts; bout duration",
        "L3": "{n} metrics: variation across the\n10 s windows of a bout",
        "L4": "{n} metrics: variation from one\nbout to the next",
        "L5": "{n} metrics: shape of the bout distribution\nand its day-to-day variability",
        "DLGI": "{n} facet scores, weighted by their\nfirst principal component"}
DLGI_C = "#2c3e50"

WIDTH_IN, HEIGHT_IN = 180 / 25.4, 183 / 25.4
FS = dict(letter=8, title=7, sub=6.5, head=6.5, small=6, tick=6)
PRINT_RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"],
    "font.size": FS["head"], "axes.labelsize": FS["head"], "axes.titlesize": FS["title"],
    "axes.labelweight": "bold",
    "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"],
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def load_variance(paths):
    """{key: [n_features, MAP PC1 share, NHANES 65+ PC1 share]} for the facets + DLGI."""
    fv = pd.read_csv(paths.results / "within_person" / "facet_variance.csv").set_index("level")
    c65 = pd.read_csv(paths.results / "nhanes_structure" /
                      "level_congruence_65.csv").set_index("level")
    out = {k: [int(fv.loc[k, "n_features"]), float(c65.loc[k, "pc1_var_rush"]),
               float(c65.loc[k, "pc1_var_nhanes"])] for k in FACET_ORDER}
    g = pd.read_csv(paths.results / "nhanes_structure" / "dlgi_variance.csv").iloc[0]
    out["DLGI"] = [len(FACET_ORDER), float(g["map"]), float(g["nhanes_65plus"])]
    bad = [k for k, v in out.items() if not all(np.isfinite(v[1:]))]
    if bad:
        raise ValueError(f"PC1 variance missing for {bad}")
    return out


def _kde(x, grid):
    """Gaussian KDE with Silverman bandwidth."""
    if len(x) < 2:
        return np.zeros_like(grid)
    sd = x.std(ddof=1)
    h = 1.06 * sd * len(x) ** (-0.2) if sd > 0 else 1e-3
    z = (grid[:, None] - x[None, :]) / h
    return np.exp(-0.5 * z ** 2).sum(axis=1) / (len(x) * h * np.sqrt(2 * np.pi))


def panel_d(axs, d, bt, day):
    ax1, ax2, ax3 = axs
    w = d["windows"]
    w = w[w.bout_id == bt.bout_id].sort_values("window_start_time")
    tw = (w.window_start_time - bt.start_time).dt.total_seconds().to_numpy()
    ax1.plot(tw, w.speed, color=R.PICK_C, lw=1.0)
    ax1.set_xlabel("Time within bout (s)")
    ax1.set_ylabel("Speed (m/s)")

    b = d["bouts"]
    bd = b[b.start_time.dt.normalize() == day]
    ax2.scatter(bd.start_time, bd.speed, s=3, color=R.BOUT_C, lw=0)
    ax2.scatter([bt.start_time], [bt.speed], s=14, color=R.PICK_C, lw=0, zorder=3)
    ax2.set_xlim(day, day + pd.Timedelta(days=1))
    ax2.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 8, 16]))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax2.set_xlabel("Time of day")

    lo, hi = b.speed.quantile([0.005, 0.995])
    grid = np.linspace(lo, hi, 200)
    days = sorted(b.start_time.dt.normalize().unique())
    for dd in days:
        x = b.speed[b.start_time.dt.normalize() == dd].dropna().to_numpy()
        if len(x) < 20:
            continue
        ax3.plot(grid, _kde(x, grid), color=R.GREY, lw=0.6, alpha=0.8)
    ax3.plot(grid, _kde(b.speed.dropna().to_numpy(), grid), color=R.PICK_C, lw=1.3)
    ax3.set_xlabel("Bout speed (m/s)")
    ax3.set_ylabel("Density")
    ax3.set_yticks([])

    # F3 and F4 share a speed axis so the two scales of variation compare directly
    y0 = min(ax1.get_ylim()[0], ax2.get_ylim()[0])
    y1 = max(ax1.get_ylim()[1], ax2.get_ylim()[1])
    ax1.set_ylim(y0, y1)
    ax2.set_ylim(y0, y1)
    ax2.tick_params(labelleft=False)
    for ax, t in zip(axs, ("Within a bout (F3)", "Between bouts (F4)", "Across days (F5)")):
        ax.set_title(t, fontsize=FS["title"], weight="bold", loc="left")
    return len(bd), len(days)


def panel_e(ax, var):
    ax.axis("off")
    ax.set_xlim(0, 1)
    rows = FACET_ORDER + ["DLGI"]
    n = len(rows)
    ax.set_ylim(0, n + 0.9)
    tag_x, tag_w, desc_x, bar_x, bar_w = 0.0, 0.27, 0.29, 0.70, 0.25
    for x, t in ((tag_x, "Facet"), (desc_x, "Input"), (bar_x, "PC1 variance")):
        ax.text(x, n + 0.55, t, fontsize=FS["head"], weight="bold", color="0.45")
    ax.add_patch(Rectangle((bar_x + 0.13, n + 0.52), 0.018, 0.2, color="0.35"))
    ax.text(bar_x + 0.153, n + 0.55, "MAP", fontsize=FS["small"], color="0.35")
    ax.add_patch(Rectangle((bar_x + 0.20, n + 0.52), 0.018, 0.2, facecolor="white",
                           edgecolor="0.35", hatch="////", lw=0.6))
    ax.text(bar_x + 0.223, n + 0.55, "NHANES", fontsize=FS["small"], color="0.35")
    for i, k in enumerate(rows):
        y = n - 1 - i + (0.0 if k != "DLGI" else -0.15)
        col = COLORS[k] if k != "DLGI" else DLGI_C
        nf, vm, vn = var[k]
        if k == "DLGI":
            ax.plot([0, 0.98], [y + 0.97, y + 0.97], color="0.7", lw=0.6)
        ax.add_patch(FancyBboxPatch((tag_x, y + 0.08), tag_w, 0.80,
                                    boxstyle="round,pad=0,rounding_size=0.02",
                                    facecolor=col, lw=0))
        tcol = "#1a1a1a" if k == "L4" else "white"
        label = f"{FNUM[k]}  {NAME[k]}" if k != "DLGI" else "DLGI"
        ax.text(tag_x + 0.012, y + 0.48, label, fontsize=FS["head"], weight="bold",
                color=tcol, va="center", linespacing=1.0)
        ax.text(desc_x, y + 0.48, DESC[k].format(n=nf), fontsize=FS["small"], va="center",
                color="0.15", linespacing=1.15)
        ax.annotate("", xy=(bar_x - 0.012, y + 0.48), xytext=(bar_x - 0.05, y + 0.48),
                    arrowprops=dict(arrowstyle="-|>", color="0.6", lw=1.0))
        for j, (v, solid) in enumerate(((vm, True), (vn, False))):
            yb = y + 0.52 - j * 0.34
            ax.add_patch(Rectangle((bar_x, yb), bar_w, 0.26, facecolor="#ececec",
                                   edgecolor="#cccccc", lw=0.5))
            if solid:
                ax.add_patch(Rectangle((bar_x, yb), bar_w * v, 0.26, facecolor=col, lw=0))
            else:
                ax.add_patch(Rectangle((bar_x, yb), bar_w * v, 0.26, facecolor="white",
                                       edgecolor=col, hatch="////", lw=0.6))
            ax.text(bar_x + bar_w * v + 0.008, yb + 0.13, f"{v * 100:.0f}%",
                    fontsize=FS["small"], va="center", color=col,
                    weight="bold" if solid else "normal")


def _label(fig, ax, key, title, sub=None, dy=0.012):
    """Bold letter + bold title, optional grey text right after it."""
    y = ax.get_position().y1 + dy
    fig.text(0.015, y, key, fontsize=FS["letter"], weight="bold", va="baseline")
    t = fig.text(0.05, y, title, fontsize=FS["title"], weight="bold", va="baseline")
    if sub:
        fig.canvas.draw()
        x1 = fig.transFigure.inverted().transform(t.get_window_extent().corners()[-1])[0]
        fig.text(x1 + 0.01, y, sub, fontsize=FS["sub"], color="0.3", va="baseline")


def main(paths=None):
    paths = paths or load_paths()
    if not paths.map.fig1_recording:
        print("[skip] Fig1: config key map.fig1_recording is not set")
        return
    with plt.rc_context(PRINT_RC):
        _build(paths)


def _build(paths):
    d = R.resolve_inputs(paths)
    acc, t0, fs = R.load_signal(d["raw_path"])
    if not R.check_alignment(d, acc, t0, fs)["passes"]:
        raise RuntimeError("Figure 1: bout timestamps do not locate walking in the raw file")
    var = load_variance(paths)
    bt = R.pick_bout(d)
    day = bt.start_time.normalize()

    fig = plt.figure(figsize=(WIDTH_IN, HEIGHT_IN))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.5, 1.25, 0.95, 1.9], hspace=0.5,
                          left=0.135, right=0.975, top=0.965, bottom=0.02)
    gsAB = gs[0].subgridspec(2, 1, height_ratios=[1.0, 0.42], hspace=0.38)
    gsC = gs[1].subgridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.32)
    gsD = gs[2].subgridspec(1, 3, wspace=0.28)
    axA = fig.add_subplot(gsAB[0])
    axB = fig.add_subplot(gsAB[1], sharex=axA)
    axC = fig.add_subplot(gsC[0])
    axCv = fig.add_subplot(gsC[1])
    axD = [fig.add_subplot(gsD[i]) for i in range(3)]
    axE = fig.add_subplot(gs[3])
    pe = axE.get_position()
    axE.set_position([0.05, pe.y0, 0.93, pe.height])   # panel e uses the full width

    R.panel_a(axA, acc, t0, fs, day)
    n_day = R.panel_b(axB, d, day, bt)
    axB.set_ylabel("Gait bout\ndetection")
    R.panel_c(axC, axCv, d, acc, t0, fs, bt,
              sizes=dict(win=FS["small"], head=FS["head"], row=FS["small"],
                         family="sans-serif"))
    n_day_d, _ = panel_d(axD, d, bt, day)
    if n_day_d != n_day:
        raise RuntimeError(f"panels b and d disagree on the day's bouts ({n_day} vs {n_day_d})")
    panel_e(axE, var)

    b = d["bouts"]
    sel = b[(b.end_time > day) & (b.start_time < day + pd.Timedelta(days=1))]
    _label(fig, axA, "a", "Daily physical activity", "(arm, trunk, walking, standing, sitting)")
    _label(fig, axB, "b", "Gait bout quantity (F1)",
           f"{len(sel)} gait bouts/24 h; {float(sel.total_steps.sum()):,.0f} steps/24 h")
    _label(fig, axC, "c", "Gait bout characteristics (F2)")
    _label(fig, axD[0], "d", "Gait bout variability (F3–F5)", dy=0.03)
    _label(fig, axE, "e", "Quantifying facets and composite")
    for ax in [axA, axB, axC] + axD:
        for lab in ax.get_xticklabels() + ax.get_yticklabels():
            lab.set_fontweight("bold")

    mid = bt.start_time + pd.Timedelta(seconds=bt.duration_sec / 2)
    fig.add_artist(ConnectionPatch(
        xyA=(mdates.date2num(mid), 0.0), coordsA=axB.transData,
        xyB=(1.0, 0.9), coordsB=axC.transAxes,
        connectionstyle="angle,angleA=90,angleB=0,rad=0",
        arrowstyle="-|>", mutation_scale=7, lw=0.8, color=R.PICK_C, shrinkA=1, shrinkB=2))

    paths.figures.mkdir(parents=True, exist_ok=True)
    out = paths.figures / "Fig1.png"
    fig.savefig(out, dpi=600)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[fig] {out}")


if __name__ == "__main__":
    main()
