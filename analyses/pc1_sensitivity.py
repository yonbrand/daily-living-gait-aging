"""Is the first principal component enough? (Supplementary Table 13.)

Two alternative scores of each facet, against the paper's PC1 score:
  EQ   equal weights: mean of the standardized metrics, each signed by its PC1 loading
  PC2  the second principal component of the same metrics, oriented positively with
       the clinic walk (PC2 has no natural "better" direction)
plus the DLGI built from the PC1 and from the EQ facet scores (frozen DLGI weights).
For each: the within-person slope (the Fig. 2 random-slope model, on the common
longitudinal sample) and the mortality hazard ratio (the Table 2 model and sample).
Scores are fit on the full frame and only then restricted to each analysis sample.
The recomputed PC1 must match the paper's score (r > 0.999) or the run stops.

Writes results/pc1_sensitivity/pc1_sensitivity.csv.

    python -m analyses.pc1_sensitivity
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

from dlgait import within_person as W  # noqa: E402
from dlgait.cohorts.map import load_visits  # noqa: E402
from dlgait.columns import AGE_COL, CLINIC_REF, COVARS, ID_COL  # noqa: E402
from dlgait.config import load_paths  # noqa: E402
from dlgait.facets import (DLGI_WEIGHTS, FACETS, REPORTED, resolve_facets,  # noqa: E402
                           weighted_index)
from dlgait.outcomes.cox import fit_predictor  # noqa: E402
from dlgait.outcomes.scores import MORT_Z, mortality_score_frame  # noqa: E402
from dlgait.stats.lmm import fit_aging  # noqa: E402

DEMOG = ["base_age_c", *COVARS]
SCORES = ("PC1", "EQ", "PC2")


def variants(data, cols, fit_rows, clinic=CLINIC_REF):
    """PC1, EQ and PC2 scores for every row of `data`, standardization and loadings fit
    on `fit_rows`. Rows with no observed metric are NaN. PC1 and PC2 are oriented
    positively with the clinic walk on the fit rows; EQ signs each metric by its
    oriented PC1 loading."""
    cols = [c for c in cols if c in data.columns]
    empty = data[cols].isna().all(axis=1)
    fit = fit_rows & ~empty
    mu, sd = data.loc[fit, cols].mean(), data.loc[fit, cols].std().replace(0, 1.0)
    Z = ((data[cols] - mu) / sd).fillna(0.0)
    pca = PCA(n_components=2).fit(Z.values[fit.values])
    S = pca.transform(Z.values)
    out = {}
    for name, j in (("PC1", 0), ("PC2", 1)):
        s = pd.Series(S[:, j], index=data.index)
        d = pd.concat([s[fit], data.loc[fit, clinic]], axis=1).dropna()
        sign = -1.0 if d.iloc[:, 0].corr(d.iloc[:, 1]) < 0 else 1.0
        out[name] = (sign * s).mask(empty)
        if name == "PC1":
            w = np.sign(sign * pca.components_[0])
    out["EQ"] = pd.Series(Z.values @ w / len(cols), index=data.index).mask(empty)
    return out


def _z(s):
    return (s - s.mean()) / (s.std() or 1.0)


def _dlgi(parts):
    wsum = sum(DLGI_WEIGHTS[k] for k in parts)
    return sum(DLGI_WEIGHTS[k] * v for k, v in parts.items()) / wsum


def mortality(paths):
    """Hazard ratios of every score on the Table 2 frame and sample."""
    df = load_visits(paths)
    facets = resolve_facets(df, verbose=False)
    frame, extra = mortality_score_frame(df, paths, facets, restrict=False)
    allrows = pd.Series(True, index=frame.index)
    zs = {}
    for k in FACETS:
        for name, s in variants(frame, facets[k], allrows).items():
            zs[(k, name)] = _z(s)
    for name in ("PC1", "EQ"):
        zs[("MI", name)] = _z(_dlgi({k: zs[(k, name)] for k in FACETS}))
    for (k, name), s in zs.items():
        frame[f"_{k}_{name}"] = s.values
    need = [MORT_Z[k] for k in REPORTED]
    frame = frame[frame[need].notna().all(axis=1)].copy()
    for k in [*FACETS, "MI"]:
        r = frame[[f"_{k}_PC1", MORT_Z[k]]].corr().iloc[0, 1]
        if not r > 0.999:
            raise SystemExit(f"mortality: recomputed PC1 for {k} r={r:.4f}")
    frame = frame.rename(columns={"followup": "_time", "died": "_event"})
    rows = {}
    for (k, name) in zs:
        col = f"_{k}_{name}"
        sub = frame[["_time", "_event", col] + DEMOG + extra].dropna()
        rows[(k, name)] = fit_predictor(sub, col, col, DEMOG, extra, standardize=False)
    return rows, len(frame), int(frame["_event"].sum())


def slopes(paths):
    """Within-person slopes of every score on the common longitudinal sample, scores
    fit on the first recordings of the full table."""
    full = W.score_map(W.load_map(paths))
    facets = full.attrs["facets"]
    first = full.groupby(ID_COL)[AGE_COL].transform("min") == full[AGE_COL]
    first &= ~full.duplicated(subset=[ID_COL, AGE_COL])
    cols = {}
    for k in FACETS:
        for name, s in variants(full, facets[k], first).items():
            full[f"_{k}_{name}"] = s
            cols[(k, name)] = f"_{k}_{name}"
    for name in ("PC1", "EQ"):
        full[f"_MI_{name}"] = weighted_index(full, {k: f"_{k}_{name}" for k in FACETS},
                                             DLGI_WEIGHTS)
        cols[("MI", name)] = f"_MI_{name}"
    keep = full[[f"pc_{k}" for k in REPORTED]].notna().all(axis=1)
    d, first = full[keep].copy(), first[keep]
    for k in [*FACETS, "MI"]:
        r = d[[f"_{k}_PC1", f"pc_{k}"]].corr().iloc[0, 1]
        if not r > 0.999:
            raise SystemExit(f"slopes: recomputed PC1 for {k} r={r:.4f}")
    base = d[first]
    res = {key: fit_aging(d, c) for key, c in cols.items()}
    corr = {k: base[[f"_{k}_PC1", f"_{k}_EQ"]].dropna().corr().iloc[0, 1]
            for k in [*FACETS, "MI"]}
    return res, corr


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    mort, n, deaths = mortality(paths)
    print(f"[mortality] n={n} deaths={deaths}")
    sl, corr = slopes(paths)
    rows = []
    for k in [*FACETS, "MI"]:
        for name in SCORES:
            if (k, name) not in sl:
                continue
            s, m = sl[(k, name)], mort.get((k, name))
            rows.append({"facet": k, "score": name,
                         "r_with_PC1_baseline": corr[k] if name == "EQ" else np.nan,
                         "slope": s["within_slope"] if s else np.nan,
                         "slope_lo": s["ci_lo"] if s else np.nan,
                         "slope_hi": s["ci_hi"] if s else np.nan,
                         "slope_p": s["p"] if s else np.nan,
                         "slope_model": s["model"] if s else None,
                         "HR": m["HR"] if m else np.nan,
                         "HR_lo": m["ci_lo"] if m else np.nan,
                         "HR_hi": m["ci_hi"] if m else np.nan,
                         "HR_p": m["p"] if m else np.nan,
                         "mort_n": n, "mort_deaths": deaths})
    out = paths.results / "pc1_sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "pc1_sensitivity.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
