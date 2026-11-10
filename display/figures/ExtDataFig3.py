"""Extended Data Fig. 3 (facets and the DLGI) and Supplementary Fig. 2 (non-gait measures and the GSI):
Spearman correlations with age and sex and the sex difference in the age correlation
(delta-rho), MAP first recordings and NHANES ages 20-79. Both slots share one sample and
one colour scale. Reads results/within_person/age_sex_correlations.csv."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dlgait import within_person as W
from dlgait.config import load_paths
from dlgait.facets import DOMAINS, FACETS
from dlgait.plotting import DPI, plt, pub_style

COLS = ["Age", "Sex\n(male)", "Age × Sex\n(Δρ)"]
FIELDS = [("r_age", "p_age"), ("r_sex", "p_sex"), ("r_agexsex", "p_agexsex")]
LABEL = {**W.TITLE, "L3": "F3  within-bout var.", "L4": "F4  bout-to-bout var.",
         "L5": "F5  distrib. structure & stability"}
SLOTS = {"ExtDataFig3": [*FACETS, "MI"], "FigS2": [*DOMAINS, "GSI"]}


def _matrix(t, cohort):
    t = t[t["cohort"] == cohort].set_index("key").loc[W.AGE_SEX_KEYS]
    R = np.column_stack([t[r].to_numpy(float) for r, _ in FIELDS])
    P = np.column_stack([t[p].to_numpy(float) for _, p in FIELDS])
    return R, P


def _panel(ax, R, P, vmax, title, ylabels, keys):
    im = ax.imshow(R, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(COLS)))
    ax.set_xticklabels(COLS, fontsize=11)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([LABEL[k] for k in keys] if ylabels else [""] * len(keys),
                       fontsize=10.5)
    if "MI" in keys:
        i = keys.index("MI")
        if i > 0:
            ax.axhline(i - 0.5, color="#444", lw=1.0)
        if i + 1 < len(keys):
            ax.axhline(i + 0.5, color="#222", lw=1.4)
    if "GSI" in keys and keys.index("GSI") > 0:
        ax.axhline(keys.index("GSI") - 0.5, color="#888", lw=1.0, ls=(0, (4, 3)))
    for i in range(len(keys)):
        for j in range(len(COLS)):
            if not np.isfinite(R[i, j]):
                continue
            star = "*" if P[i, j] < 0.05 else ""
            ax.text(j, i, f"{R[i, j]:+.2f}{star}", ha="center", va="center",
                    color="white" if abs(R[i, j]) > 0.6 * vmax else "#222", fontsize=10.5)
    ax.set_title(title, fontsize=11, pad=8)
    return im


def main(paths=None):
    paths = paths or load_paths()
    t = pd.read_csv(paths.results / "within_person" / "age_sex_correlations.csv")
    Ra, Pa = _matrix(t, "MAP")
    Rb, Pb = _matrix(t, "NHANES")
    vmax = max(0.1, float(np.ceil(np.nanmax(np.abs(np.concatenate([Ra, Rb]))) * 10) / 10))
    pub_style()
    for slot, keys in SLOTS.items():
        rows = [W.AGE_SEX_KEYS.index(k) for k in keys]
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 0.72 * len(keys) + 1.1),
                                 squeeze=False)
        _panel(axes[0][0], Ra[rows], Pa[rows], vmax, "a  Rush MAP", True, keys)
        im = _panel(axes[0][1], Rb[rows], Pb[rows], vmax, "b  NHANES", False, keys)
        cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.046, pad=0.04)
        cb.set_label("Spearman ρ  (last column: Δρ)", fontsize=10)
        out = paths.figures / f"{slot}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, bbox_inches="tight", dpi=DPI)
        plt.close(fig)
        print(f"[fig] {out}")


if __name__ == "__main__":
    main()
