"""Super movers versus their age peers: differences at the qualifying visit and in
subsequent annual change, for the ten wrist scores and the clinical measures.

    python -m analyses.supermovers
Writes results/supermovers/{slopes,clinical_slopes,lines,cohort}.csv and
trajectories.csv (per-visit scores keyed by a sequential participant number, for the
trajectory figure; gitignored like everything under results/).
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from dlgait import supermovers as S  # noqa: E402
from dlgait.cohorts.map import load_visits  # noqa: E402
from dlgait.columns import AGE_COL, COVARS, DEVICE_COL, ID_COL  # noqa: E402
from dlgait.config import load_paths  # noqa: E402


def main(paths=None):
    warnings.simplefilter("ignore")
    paths = paths or load_paths()
    out = paths.results / "supermovers"
    out.mkdir(parents=True, exist_ok=True)
    df = load_visits(paths).dropna(subset=[ID_COL, AGE_COL] + COVARS + [DEVICE_COL]).copy()
    df, score_cols = S.build_scores(df)
    idx = S.assign_phenotype(S.eligible_index(df))
    n_super = int(idx["super"].sum())
    print(f"[cohort] {len(idx)} eligible, {n_super} super movers")
    slopes, lines, _ = S.compare_slopes(df, idx, score_cols)
    # the figure draws every post-index visit, not only those complete on all ten scores
    post = S.post_index_visits(df, idx).merge(idx[[ID_COL, "super"]], on=ID_COL, how="inner")
    slopes.to_csv(out / "slopes.csv", index=False)
    S.compare_clinical_slopes(df, idx).to_csv(out / "clinical_slopes.csv", index=False)
    pd.DataFrame([{"n_eligible": len(idx), "n_super": n_super,
                   "n_peer": len(idx) - n_super}]).to_csv(out / "cohort.csv", index=False)
    pd.DataFrame([{"key": k, "group": g, "t": x, "score": y}
                  for k, ln in lines.items() for g, (xs, ys) in ln.items()
                  for x, y in zip(xs, ys)]).to_csv(out / "lines.csv", index=False)
    pid = {p: i for i, p in enumerate(sorted(post[ID_COL].unique()))}
    traj = post[["t_study", "super"] + list(score_cols.values())].copy()
    traj.insert(0, "participant", post[ID_COL].map(pid))
    traj.to_csv(out / "trajectories.csv", index=False)
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
