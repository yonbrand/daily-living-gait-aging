"""Table 2 (gait facets and DLGI) and Supplementary Table 5 (non-gait measures and
GSI): hazard ratios per SD for mortality and the three incident outcomes in MAP.
Each table is one BH-FDR family over all of its cells (24 and 16 tests). Reads
results/map_mortality and results/map_incident (confirmed onset)."""
from __future__ import annotations

from dlgait.config import load_paths
from display.tables._outcomes import OUTCOMES, bh, load_hr, write

GAIT = [("L1", "F1  typical performance"), ("L2", "F2  gait quantity"),
        ("L3", "F3  within-bout variability"), ("L4", "F4  bout-to-bout variability"),
        ("L5", "F5  distributional structure and stability"), ("MI", "DLGI")]
NONGAIT = [("PA", "Physical activity"), ("SLEEP", "Sleep"),
           ("CIRC", "Circadian rest-activity rhythm"), ("GSI", "Global Sensor Index")]


def table(d, rows):
    d = d.set_index(["outcome", "key"])
    cells = [(oc, k) for oc, _ in OUTCOMES for k, _ in rows]
    q = dict(zip(cells, bh([d.loc[c, "p"] for c in cells])))
    head = ["Measure"]
    for oc, lab in OUTCOMES:
        r = d.loc[(oc, rows[0][0])]
        what = "deaths" if oc == "mortality" else "cases"
        head.append(f"{lab} (n = {int(r['n'])}, {int(r['events'])} {what})")
    out = [head]
    for k, name in rows:
        line = [name]
        for oc, _ in OUTCOMES:
            r = d.loc[(oc, k)]
            star = "*" if q[(oc, k)] < 0.05 else ""
            line.append("%.2f (%.2f–%.2f)%s" % (r["HR"], r["ci_lo"], r["ci_hi"], star))
        out.append(line)
    return out


def main(paths=None):
    paths = paths or load_paths()
    d = load_hr(paths)
    write(table(d, GAIT), paths.tables / "Table2.csv")
    write(table(d, NONGAIT), paths.tables / "TableS5.csv")


if __name__ == "__main__":
    main()
