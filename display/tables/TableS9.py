"""Supplementary Table 9: incremental prognostic value of successive mobility
measures. Reads results/incremental_ladder/volume_anchor_incremental.csv. The
likelihood-ratio chi-square is recovered from the stored p and df. The "entered last"
row's likelihood-ratio P carries a BH q across the four outcomes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from dlgait.config import load_paths
from display.tables._outcomes import OUTCOMES, bh, dec, pval, write

RUNGS = [("PA_alone", "+ physical activity"), ("L2_beyond_PA", "+ gait quantity"),
         ("PUBSET_beyond_PA_L2", "+ Facets 2, 3, 4 and 5"),
         ("L5_beyond_all",
          "Distribution shape and day-to-day variability entered last (1 df)")]
LAST = "L5_beyond_all"


def P(p):
    s = pval(p)
    return f"P < {s[1:]}" if s.startswith("<") else f"P = {s}"


def main(paths=None):
    paths = paths or load_paths()
    d = pd.read_csv(paths.results / "incremental_ladder" / "volume_anchor_incremental.csv")
    out = [["Outcome and model step", "Hazard ratio per SD (95% CI)",
            "Likelihood-ratio chi-square (df), P",
            "Cross-validated c, change (95% CI), P, q"]]
    last = d[d["contrast"] == LAST].set_index("outcome")
    q_last = dict(zip([oc for oc, _ in OUTCOMES],
                      bh([last.loc[oc, "lr_p"] for oc, _ in OUTCOMES])))
    for oc, lab in OUTCOMES:
        sub = d[d["outcome"] == oc].set_index("contrast")
        first = sub.loc[RUNGS[0][0]]
        out.append([f"{lab} (n = {int(first['n'])}, {int(first['events'])} events)",
                    "", "", ""])
        for key, label in RUNGS:
            r = sub.loc[key]
            hr = ("" if not np.isfinite(r["HR"])
                  else f"{r['HR']:.2f} ({r['ci_lo']:.2f} to {r['ci_hi']:.2f})")
            x2 = chi2.isf(max(float(r["lr_p"]), np.finfo(float).tiny), int(r["lr_df"]))
            lr = f"{x2:.1f} ({int(r['lr_df'])}), {P(r['lr_p'])}"
            if key == LAST:
                lr += f", q = {pval(q_last[oc])}"
            c = (f"{r['cv_adj_cov_c_index']:.3f} to {r['cv_adj_c_index']:.3f}; "
                 f"{dec(r['delta_c_meas'])} ({dec(r['dcm_lo'])} to {dec(r['dcm_hi'])}); "
                 f"{P(r['dcm_p'])}")
            if np.isfinite(r.get("q_dcm_fig", np.nan)):
                c += f", q = {pval(r['q_dcm_fig'])}"
            out.append([label, hr, lr, c])
    write(out, paths.tables / "TableS9.csv")


if __name__ == "__main__":
    main()
