"""Extended Data Fig. 3: Spearman correlations of the five gait facets and the DLGI with
age and sex and the sex difference in the age correlation (delta-rho), MAP first
recordings and NHANES ages 20-79, at Nature print size (170 mm wide, Arial 6-7 pt).
Mirrors rush_pipeline runs/longitudinal/aging_levels/_fig_age_sex.py (gait rows, drawn
order gait quantity first). Reads results/within_person/age_sex_correlations.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dlgait import within_person as W
from dlgait.config import load_paths
from dlgait.plotting import DPI, plt, pub_style

COLS = ["Age", "Sex\n(male)", "Age × Sex\n(Δρ)"]
FIELDS = [("r_age", "p_age"), ("r_sex", "p_sex"), ("r_agexsex", "p_agexsex")]
LABEL = {**W.TITLE, "L3": "F3  within-bout var.", "L4": "F4  bout-to-bout var.",
         "L5": "F5  dist. shape & day-to-day var."}
SLOTS = {"ExtDataFig3": ["L2", "L1", "L3", "L4", "L5", "MI"]}   # drawn order


def _matrix(t, cohort):
    t = t[t["cohort"] == cohort].set_index("key").loc[W.AGE_SEX_KEYS]
    R = np.column_stack([t[r].to_numpy(float) for r, _ in FIELDS])
    P = np.column_stack([t[p].to_numpy(float) for _, p in FIELDS])
    return R, P


def _panel(ax, R, P, vmax, title, ylabels, keys):
    im = ax.imshow(R, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels(COLS, fontsize=6.5)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([LABEL[k] for k in keys] if ylabels else [""] * len(keys),
                       fontsize=6.5)
    if "MI" in keys:
        i = keys.index("MI")
        if i > 0:
            ax.axhline(i - 0.5, color="#444", lw=0.6)
        if i + 1 < len(keys):
            ax.axhline(i + 0.5, color="#222", lw=0.8)
    if "GSI" in keys and keys.index("GSI") > 0:
        ax.axhline(keys.index("GSI") - 0.5, color="#888", lw=0.6, ls=(0, (4, 3)))
    for i in range(len(keys)):
        for j in range(len(COLS)):
            if not np.isfinite(R[i, j]):
                continue
            star = "*" if P[i, j] < 0.05 else ""
            ax.text(j, i, f"{R[i, j]:+.2f}{star}", ha="center", va="center",
                    color="white" if abs(R[i, j]) > 0.6 * vmax else "#222", fontsize=6)
    ax.set_title(title, fontsize=7, pad=4)
    ax.tick_params(length=2, width=0.5)
    return im


def main(paths=None):
    paths = paths or load_paths()
    t = pd.read_csv(paths.results / "within_person" / "age_sex_correlations.csv")
    Ra, Pa = _matrix(t, "MAP")
    Rb, Pb = _matrix(t, "NHANES")
    vmax = max(0.1, float(np.ceil(np.nanmax(np.abs(np.concatenate([Ra, Rb]))) * 10) / 10))
    pub_style()
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})
    for slot, keys in SLOTS.items():
        rows = [W.AGE_SEX_KEYS.index(k) for k in keys]
        fig, axes = plt.subplots(1, 2, figsize=(170 / 25.4, 0.42 * len(keys) + 0.7),
                                 squeeze=False)
        _panel(axes[0][0], Ra[rows], Pa[rows], vmax, "a  Rush MAP", True, keys)
        im = _panel(axes[0][1], Rb[rows], Pb[rows], vmax, "b  NHANES", False, keys)
        cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.046, pad=0.04)
        cb.set_label("Spearman ρ  (last column: Δρ)", fontsize=6.5)
        cb.ax.tick_params(labelsize=6, length=2, width=0.5)
        cb.outline.set_linewidth(0.5)
        out = paths.figures / f"{slot}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=DPI)
        with plt.rc_context({"pdf.fonttype": 42}):      # editable text for the journal
            fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)
        print(f"[fig] {out}")


if __name__ == "__main__":
    main()
