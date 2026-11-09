"""Compare regenerated display items with the manuscript.

Tables: every display/tables writer emits output/tables/<slot>.csv laid out exactly as the
printed table (header row included, cells as printed strings). Each cell is compared as a
string with tests/expected/tables/<slot>.json. Only typography is normalised: runs of
whitespace, and the minus sign (U+2212) against the hyphen. A difference passes only when
tests/expected/known_differences.json lists it with the decision taken.

Text numbers: reports how many numbers in tests/expected/text_numbers.json still have no
"source" mapping.

    python tests/verify.py [--only Table2 TableS4 ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dlgait.config import load_paths  # noqa: E402

EXPECTED = REPO / "tests" / "expected"


def norm(cell: str) -> str:
    return re.sub(r"\s+", " ", cell.replace("−", "-")).strip()


def load_known() -> dict:
    f = EXPECTED / "known_differences.json"
    if not f.exists():
        return {}
    return {(d["slot"], d["row"], d["col"]): d for d in json.loads(f.read_text(encoding="utf-8"))}


def compare_table(slot: str, produced: Path, known: dict) -> tuple[str, list[str]]:
    exp = json.loads((EXPECTED / "tables" / f"{slot}.json").read_text(encoding="utf-8"))["rows"]
    if not produced.exists():
        return "MISSING", []
    with open(produced, encoding="utf-8", newline="") as f:
        got = list(csv.reader(f))
    if len(got) != len(exp):
        return "FAIL", [f"{len(got)} rows produced, {len(exp)} in manuscript"]
    problems, allowed = [], 0
    for r, (er, gr) in enumerate(zip(exp, got)):
        if len(er) != len(gr):
            problems.append(f"row {r}: {len(gr)} cells produced, {len(er)} in manuscript")
            continue
        for c, (e, g) in enumerate(zip(er, gr)):
            if norm(e) == norm(g):
                continue
            k = known.get((slot, r, c))
            if k and norm(k["manuscript"]) == norm(e) and norm(k["code"]) == norm(g):
                allowed += 1
                continue
            problems.append(f"[{r},{c}] manuscript {e!r} produced {g!r}")
    if problems:
        return "FAIL", problems
    return ("PASS" if not allowed else f"PASS ({allowed} known differences)"), []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    tables_dir = load_paths().tables
    known = load_known()
    slots = sorted(p.stem for p in (EXPECTED / "tables").glob("*.json"))
    if args.only:
        slots = [s for s in slots if s in args.only]
    failed = 0
    for slot in slots:
        status, problems = compare_table(slot, tables_dir / f"{slot}.csv", known)
        print(f"{slot:10s} {status}")
        for p in problems[:20]:
            print(f"           {p}")
        if len(problems) > 20:
            print(f"           ... {len(problems) - 20} more")
        failed += status in ("FAIL", "MISSING")
    tn_file = EXPECTED / "text_numbers.json"
    if tn_file.exists():
        tn = json.loads(tn_file.read_text(encoding="utf-8"))
        print(f"\ntext numbers: {sum(not e['source'] for e in tn)} of {len(tn)} not yet mapped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
