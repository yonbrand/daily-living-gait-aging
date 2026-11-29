"""Table 2: hazard ratios per SD of the gait facets, the DLGI and physical activity for
mortality and the three incident outcomes in MAP. One BH-FDR family over all 28 cells.
Reads results/map_mortality and results/map_incident (confirmed onset)."""
from __future__ import annotations

from dlgait.config import load_paths
from display.labels import REPORTED_ORDER, flabel
from display.tables._outcomes import OUTCOMES, bh, load_hr, write

ROWS = [(k, flabel(k)) for k in REPORTED_ORDER]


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
    write(table(d, ROWS), paths.tables / "Table2.csv")


if __name__ == "__main__":
    main()
