"""Fill the "source" field of tests/expected/text_numbers.json from mapping files.

Each mapping file is a JSON object {"<section>|<first 60 chars of sentence>|<number>":
"<source>"}; the first match per number occurrence wins. Existing sources are kept.

    python tools/merge_text_sources.py mapping1.json [mapping2.json ...]
"""
import json
import sys
from pathlib import Path

TN = Path(__file__).resolve().parents[1] / "tests" / "expected" / "text_numbers.json"


def main():
    entries = json.loads(TN.read_text(encoding="utf-8"))
    mapping = {}
    for f in sys.argv[1:]:
        for k, v in json.loads(Path(f).read_text(encoding="utf-8")).items():
            mapping.setdefault(k, v)
    filled = 0
    used = set()
    for e in entries:
        key = f"{e['section']}|{e['sentence'][:60]}|{e['number']}"
        if e["source"]:
            used.add(key)
            continue
        if key in mapping:
            e["source"] = mapping[key]
            used.add(key)
            filled += 1
    TN.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    unused = sorted(set(mapping) - used)
    print(f"filled {filled}; {sum(not e['source'] for e in entries)} of {len(entries)} "
          f"still unmapped; {len(unused)} mapping keys matched nothing")
    for k in unused:
        print("  unmatched:", k)


if __name__ == "__main__":
    main()
