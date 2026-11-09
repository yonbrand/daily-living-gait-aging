"""Extended Data Table 2: clinical utility of the DLGI relative to clinic gait speed,
physical activity, gait quantity and daily step count (results/clinical_utility).
Also prints the O/E and calibration-slope ranges quoted in the caption."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import pandas as pd  # noqa: E402

from dlgait.clinic.fmt import est_ci, write_table  # noqa: E402
from dlgait.config import load_paths  # noqa: E402

OUTCOMES = [("mortality", "All-cause mortality"),
            ("mobility_disability_binary", "Incident mobility disability")]
NAMES = {"clinic": "clinic gait speed", "pa": "physical activity",
         "gq": "gait quantity", "steps": "daily step count"}


def main(paths=None):
    paths = paths or load_paths()
    res = paths.results / "clinical_utility"
    c = pd.read_csv(res / "contrasts.csv")
    rows = [["Outcome", "Comparison", "Δc (95% CI)", "ΔIPA (95% CI)",
             "Δ net benefit at 30% (95% CI)"]]
    for key, lab in OUTCOMES:
        for comp, name in NAMES.items():
            for con, what in [("dlgi_beyond_cmp", f"DLGI added to {name}"),
                              ("cmp_beyond_dlgi", f"{name.capitalize()} added to DLGI")]:
                s = c[(c.outcome == key) & (c.comparator == comp) & (c.contrast == con)]
                cell = {m: est_ci(*s[s.metric == m].iloc[0][["delta", "lo", "hi"]], 3)
                        for m in ["c", "ipa", "nb30"]}
                rows.append([lab, what, cell["c"], cell["ipa"], cell["nb30"]])
    write_table(rows, paths.tables / "ExtDataTable2.csv")
    m = pd.read_csv(res / "metrics.csv")
    oe = m[[f"M{i}_oe" for i in range(4)]].to_numpy()
    sl = m[[f"M{i}_cslope" for i in range(4)]].to_numpy()
    print(f"[caption] O/E {oe.min():.2f} to {oe.max():.2f}; "
          f"calibration slope {sl.min():.2f} to {sl.max():.2f}")


if __name__ == "__main__":
    main()
