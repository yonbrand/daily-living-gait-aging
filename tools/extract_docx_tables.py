"""Dump every table of the manuscript .docx to tests/expected/tables/<slot>.json.

Each table is keyed by the caption paragraph closest above it ("Table 2", "Supplementary
Table 6", ...). Cells are kept as the exact strings printed, which is what verify.py
compares against.

    python tools/extract_docx_tables.py path/to/manuscript.docx
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

OUT = Path(__file__).resolve().parents[1] / "tests" / "expected" / "tables"
CAPTION = re.compile(r"^(Supplementary |Extended Data )?Table (S?\d+)\.")


def slot_of(caption: str) -> str:
    m = CAPTION.match(caption)
    prefix = {"Supplementary ": "TableS", "Extended Data ": "ExtDataTable", None: "Table"}[m.group(1)]
    return prefix + m.group(2).lstrip("S")


def cell_text(cell) -> str:
    """Cell text without superscript runs (citation numbers)."""
    return "\n".join("".join(r.text for r in p.runs if not r.font.superscript)
                     for p in cell.paragraphs).strip()


def iter_body(doc):
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            yield Paragraph(child, doc)
        elif tag == "tbl":
            yield Table(child, doc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("docx")
    args = ap.parse_args()
    doc = docx.Document(args.docx)
    OUT.mkdir(parents=True, exist_ok=True)
    last_caption, written = None, []
    for block in iter_body(doc):
        if isinstance(block, Paragraph):
            if CAPTION.match(block.text.strip()):
                last_caption = block.text.strip()
            continue
        if last_caption is None:
            raise SystemExit("table without a caption above it")
        slot = slot_of(last_caption)
        if slot in written:
            raise SystemExit(f"two tables under one caption: {slot}")
        rows = [[cell_text(c) for c in r.cells] for r in block.rows]
        (OUT / f"{slot}.json").write_text(
            json.dumps({"slot": slot, "caption": last_caption, "rows": rows},
                       ensure_ascii=False, indent=1), encoding="utf-8")
        written.append(slot)
        last_caption = None
    print(f"{len(written)} tables: {', '.join(written)}")


if __name__ == "__main__":
    main()
