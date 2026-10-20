"""Supplementary Table 10: prognostic information retained by the DLGI against the five
facet scores and full-feature models (results/full_feature_benchmark)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd  # noqa: E402

from dlgait.clinic.fmt import fmt_p, write_table  # noqa: E402
from dlgait.config import load_paths  # noqa: E402

OUTCOMES = [("mortality", "All-cause mortality"),
            ("mobility_disability_binary", "Incident mobility disability")]
LABEL = {"A": "DLGI", "B": "Five facet scores",
         "C": "Elastic-net Cox, all gait features", "D": "XGBoost, all gait features"}


def f3(v):
    return f"{v:.3f}".replace("-0.000", "0.000")


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "full_feature_benchmark"
    c = pd.read_csv(res / "contrasts.csv")
    met = pd.read_csv(res / "metrics.csv").set_index("outcome")
    rows = [["Outcome (n/events)", "Model", "Cross-validated c", "Δc (95% CI)", "P",
             "IPA", "ΔIPA (95% CI)", "Calibration slope"]]
    for key, name in OUTCOMES:
        lab = f"{name} ({int(met.loc[key, 'n'])}/{int(met.loc[key, 'events'])})"
        o = c[c["outcome"] == key]

        def get(m, metric):
            return o[(o["model"] == m) & (o["metric"] == metric)].iloc[0]
        rows.append([lab, LABEL["A"], f3(get("B", "c")["reference"]), "reference", "",
                     f3(get("B", "ipa")["reference"]), "reference",
                     f"{get('A', 'cslope')['value']:.2f}"])
        for m in "BCD":
            r, i = get(m, "c"), get(m, "ipa")
            p = r["p_holm"] if m in "CD" else r["p_boot"]
            rows.append([lab, LABEL[m], f3(r["value"]),
                         f"{f3(r['delta'])} ({f3(r['lo'])} to {f3(r['hi'])})", fmt_p(p),
                         f3(i["value"]),
                         f"{f3(i['delta'])} ({f3(i['lo'])} to {f3(i['hi'])})",
                         f"{get(m, 'cslope')['value']:.2f}"])
    write_table(rows, paths.tables / "TableS10.csv")


if __name__ == "__main__":
    main()
