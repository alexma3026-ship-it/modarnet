"""Recount the BarBeR on-board INT8 reads of Table 5.

    python barber/summarize_barber.py
"""
import json
import statistics
from collections import defaultdict
from pathlib import Path

runs = defaultdict(dict)
for path in (Path(__file__).resolve().parent / "board").glob("*.json"):
    d = json.loads(path.read_text(encoding="utf-8"))
    runs[(d["net"], d.get("seed", 0))][d["fold"]] = d
totals = defaultdict(list)
for (net, seed), folds in sorted(runs.items()):
    assert sorted(folds) == [0, 1, 2, 3], (net, seed)
    reads = [folds[f]["zxing"] for f in range(4)]
    totals[net].append(sum(reads))
    print("%-12s seed %d  folds %s  total %d / %d" % (
        net, seed, reads, sum(reads), sum(folds[f]["count"] for f in range(4))))
for net, t in totals.items():
    if len(t) > 1:
        print("%-12s n=%d  %.1f +/- %.1f" % (net, len(t), statistics.mean(t), statistics.stdev(t)))
