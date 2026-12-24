"""Recount the per-crop results behind Tables 3 and 4.

    python evaluation/summarize_crops.py

Syn. counts valid crops of hard_test; held-out is the subset with index
200-599. Each cell is direct reads / reads after adding pure-C rectification.
Test vid. covers the 68 test-video crops that the grid step does not read.
"""
import json
from pathlib import Path

for path in sorted((Path(__file__).resolve().parent / "crops").glob("*.json")):
    d = json.loads(path.read_text(encoding="utf-8"))
    syn = [(i, s) for i, s in enumerate(d["synth"]) if s["valid"]]
    held = [s for i, s in syn if 200 <= i < 600]
    syn = [s for _, s in syn]
    test = [r for r in d["rows"] if r["set"] == "v002" and not r["grid"]]
    cell = lambda rows: "%3d / %3s of %d" % (  # noqa: E731
        sum(r["zx"] for r in rows),
        sum(r["rect"] for r in rows) if rows and "rect" in rows[0] else "-", len(rows))
    print("%-36s syn %s | held-out %s | test vid. %s" % (path.stem, cell(syn), cell(held), cell(test)))
