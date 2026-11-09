"""List every number quoted in the manuscript text, sentence by sentence.

Writes tests/expected/text_numbers.json: one entry per number with its section, sentence
and an empty "source" field. "source" is filled with the table cell or results-CSV
column that produces the number; verify.py reports entries still unmapped.
Re-running keeps existing "source" values for unchanged (section, sentence, number) keys.

Superscript runs (citations) are dropped, as are display-item references ("Table 2",
"Extended Data Fig. 4"). Figure and table captions, and the note paragraph that follows
each table, go to section "Captions".

    python tools/extract_text_numbers.py path/to/manuscript.docx
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

OUT = Path(__file__).resolve().parents[1] / "tests" / "expected" / "text_numbers.json"
HEADINGS = {"Results", "Discussion", "Methods", "Data availability", "Code availability",
            "References", "Author contributions", "Extended Data figures", "Extended Data tables",
            "Supplementary figures", "Supplementary tables"}
NUMBER = re.compile(r"(?<![\w.,])[−-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])"
                    r"|(?<![\w.,])[−-]?\d+(?:\.\d+)?(?![\w])")
ITEM_REF = re.compile(r"(?:Tables?|Figs?\.|Figures?)\s+(?:S?\d+[a-z]?(?:\s*(?:,|and|–|-|to)\s*)?)+")
CAPTION = re.compile(r"^(?:Supplementary |Extended Data )?(?:Figure|Table) S?\d+\.")
ABSTRACT_MIN_CHARS = 500   # first long paragraph after the title and author block


def body_text(p) -> str:
    return "".join(r.text for r in p.runs if not r.font.superscript).strip()


def sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.;])\s+(?=[A-Z(])", text) if s.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("docx")
    args = ap.parse_args()
    old = {}
    if OUT.exists():
        for e in json.loads(OUT.read_text(encoding="utf-8")):
            old[(e["section"], e["sentence"], e["number"], e["occurrence"])] = e["source"]
    doc = docx.Document(args.docx)
    section, entries, after_table = "Title", [], False
    abstract_i = -1
    i = -1
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "tbl":
            after_table = True          # the next paragraph is the table's note
            continue
        if tag != "p":
            continue
        p = Paragraph(child, doc)
        i += 1
        t = body_text(p)
        if section == "Title" and i > 0 and len(t) >= ABSTRACT_MIN_CHARS:
            section, abstract_i = "Abstract", i
        elif section == "Abstract" and t and i > abstract_i:
            section = "Introduction"
        if t in HEADINGS or p.style.name.startswith("Heading"):
            after_table = False
        if t in HEADINGS:
            section = t
            continue
        if not t:
            continue
        if section in ("Title", "Data availability", "Code availability", "References",
                       "Author contributions"):
            continue
        is_caption = bool(CAPTION.match(t)) or after_table
        after_table = False
        sec = "Captions" if is_caption or section.startswith(("Supplementary", "Extended Data")) else section
        for sent in sentences(t):
            masked = ITEM_REF.sub(lambda m: " " * len(m.group(0)), sent)
            seen = {}
            for m in NUMBER.finditer(masked):
                num = m.group(0)
                k = seen[num] = seen.get(num, -1) + 1
                entries.append({"section": sec, "sentence": sent, "number": num,
                                "occurrence": k,
                                "source": old.get((sec, sent, num, k), "")})
    OUT.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    by = {}
    for e in entries:
        by[e["section"]] = by.get(e["section"], 0) + 1
    print(f"{len(entries)} numbers; " + ", ".join(f"{k} {v}" for k, v in by.items()))


if __name__ == "__main__":
    main()
