"""Run the analyses and build the display items of the manuscript.

    python run.py analyses [--only NAME ...]   compute results/ (CSV)
    python run.py display  [--only SLOT ...]   build output/figures and output/tables
    python run.py verify   [--only SLOT ...]   compare tables with the manuscript
    python run.py all                          analyses, display, verify
    python run.py nhanes                       the NHANES-only items (open data)
    python run.py demo                         scoring demo on 200 public NHANES rows
                                               (no data or configuration needed)

Steps whose inputs are absent (for example the MAP table, which needs a RADC data use
agreement) are skipped with a message, not failed. Feature extraction from raw
recordings is separate: see README.md.
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO / "src"), str(REPO)]
from dlgait.config import load_paths  # noqa: E402

MAP, NHANES = "map", "nhanes"

# (module, data needed), in dependency order. Long runs (measured 30 Nov 2026, README table):
# full_feature_benchmark ~3.9 h, clinic_bivariate ~47 min, nhanes_mortality and the NHANES
# breakpoint bootstraps ~27-44 min each, within_person ~19 min, fig3_nested ~7 min.
ANALYSES = [
    ("within_person", {MAP, NHANES}),
    ("map_mortality", {MAP}),
    ("map_incident", {MAP}),
    ("pct_declining", {MAP}),
    ("pc1_sensitivity", {MAP}),
    ("incremental_ladder", {MAP}),
    ("multipc_sensitivity", {MAP}),
    ("ph_timesplit", {MAP}),
    ("clinic_comparison", {MAP}),
    ("clinic_bivariate", {MAP}),
    ("clinical_utility", {MAP}),
    ("fig3_nested", {MAP}),
    ("full_feature_benchmark", {MAP}),
    ("supermovers", {MAP}),
    ("participant_flow", {MAP}),
    ("nhanes_map_loadings", {MAP}),
    ("nhanes_index_weights", {NHANES}),
    ("nhanes_decline_onset", {NHANES}),
    ("nhanes_onset_age40", {NHANES}),
    ("nhanes_breakpoint_diff", {NHANES}),
    ("nhanes_breakpoint_sex", {NHANES}),
    ("nhanes_mortality", {NHANES}),
    ("nhanes_structure", {MAP, NHANES}),
    ("table1_characteristics", {MAP, NHANES}),
]

# (slot, module, data needed). A module may write a pair of slots (noted).
DISPLAY = [
    ("Fig1", "display.figures.Fig1", {MAP}),
    ("Fig2", "display.figures.Fig2", {MAP}),
    ("Fig3", "display.figures.Fig3", {MAP}),
    ("Fig4", "display.figures.Fig4", {NHANES}),
    ("ExtDataFig1", "display.figures.ExtDataFig1", {MAP}),
    ("ExtDataFig2", "display.figures.ExtDataFig2", {MAP, NHANES}),
    ("ExtDataFig3", "display.figures.ExtDataFig3", {MAP, NHANES}),
    ("ExtDataFig4", "display.figures.ExtDataFig4", {MAP}),
    ("FigS1", "display.figures.FigS1", {MAP}),
    ("FigS2", "display.figures.FigS2", {MAP, NHANES}),
    ("ExtDataFig5", "display.figures.ExtDataFig5", {MAP, NHANES}),
    ("ExtDataFig6", "display.figures.ExtDataFig6", {MAP}),
    ("Table1", "display.tables.Table1", {MAP, NHANES}),
    ("Table2", "display.tables.Table2", {MAP}),
    ("Table3", "display.tables.Table3", {NHANES}),
    ("TableS1", "display.tables.TableS1", {MAP}),
    ("TableS2", "display.tables.TableS2", {MAP, NHANES}),
    ("ExtDataTable1", "display.tables.ExtDataTable1", {MAP}),
    ("TableS3", "display.tables.TableS3", {MAP}),
    ("TableS4", "display.tables.TableS4", {MAP}),
    ("TableS5", "display.tables.TableS5", {MAP, NHANES}),
    ("TableS6", "display.tables.TableS6", {MAP}),
    ("TableS7", "display.tables.TableS7", {MAP}),
    ("ExtDataTable2", "display.tables.ExtDataTable2", {MAP}),
    ("TableS8", "display.tables.TableS8", {MAP}),
    ("TableS9", "display.tables.TableS9", {MAP}),
    ("ExtDataTable3", "display.tables.ExtDataTable3", {NHANES}),
    ("TableS10", "display.tables.TableS10", {NHANES}),
    ("TableS11", "display.tables.TableS11", {MAP}),
    ("TableS12", "display.tables.TableS12", {MAP}),
    ("TableS13", "display.tables.TableS13", {MAP}),
    ("TableS14", "display.tables.TableS14", {MAP}),
    ("TableS15", "display.tables.TableS15", {MAP}),
    ("TableS16", "display.tables.TableS16", {MAP}),
]


def available(paths) -> set:
    have = set()
    if Path(paths.map.visits).exists():
        have.add(MAP)
    if Path(paths.nhanes.summary).exists():
        have.add(NHANES)
    return have


def run_step(label, module, needs, have, paths) -> bool:
    missing = needs - have
    if missing:
        print(f"[skip] {label}: needs {', '.join(sorted(missing)).upper()} data")
        return True
    t0 = time.time()
    print(f"[run ] {label}", flush=True)
    importlib.import_module(module).main(paths)
    print(f"[done] {label} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return True


def run_analyses(paths, have, only=None, scope=None):
    for name, needs in ANALYSES:
        if (only and name not in only) or (scope and needs != scope):
            continue
        run_step(name, f"analyses.{name}", needs, have, paths)


def run_display(paths, have, only=None, scope=None) -> list:
    """Build each display item; a failing item is reported and skipped so the rest still
    build. Returns the slots that failed."""
    import traceback

    import matplotlib
    failed = []
    for slot, module, needs in DISPLAY:
        if (only and slot not in only) or (scope and needs != scope):
            continue
        # each display item starts from the same plotting defaults, whatever ran before
        with matplotlib.rc_context():
            try:
                run_step(slot, module, needs, have, paths)
            except Exception:  # noqa: BLE001 - one item must not stop the others
                traceback.print_exc()
                print(f"[FAIL] {slot}", flush=True)
                failed.append(slot)
    if failed:
        print(f"display items that failed: {', '.join(failed)}", flush=True)
    return failed


def run_verify(only=None):
    cmd = [sys.executable, str(REPO / "tests" / "verify.py")]
    if only:
        cmd += ["--only", *only]
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["analyses", "display", "verify", "all", "nhanes",
                                                "demo"])
    ap.add_argument("--only", nargs="*", help="analysis names or display slots")
    args = ap.parse_args()
    if args.command == "demo":
        from dlgait.demo import main as demo
        return demo()
    paths = load_paths()
    have = available(paths)
    print(f"data available: {', '.join(sorted(have)).upper() or 'none'}")
    if args.command in ("analyses", "all"):
        run_analyses(paths, have, args.only)
    failed = []
    if args.command in ("display", "all"):
        failed = run_display(paths, have, args.only)
    if args.command == "nhanes":
        run_analyses(paths, have, scope={NHANES})
        failed = run_display(paths, have, scope={NHANES})
        rc = run_verify([s for s, _, n in DISPLAY if n == {NHANES} and s.startswith("Table")])
        return rc or int(bool(failed))
    if args.command in ("verify", "all"):
        return run_verify(args.only) or int(bool(failed))
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
