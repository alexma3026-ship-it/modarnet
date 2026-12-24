"""Recount the P0 run that compares the adapted EgoQR with `orig` (Section 6.4).

    python scheduling/p0_egoqr.py

The two schedules alternate frame by frame. Eligible frames are located frames
that full-frame direct decoding did not read.
"""
import re
import statistics
from pathlib import Path

LOG = Path(__file__).resolve().parent / "logs" / "p0_egoqr_vs_orig.txt"
PAYLOAD, BUDGET_US = "RK3568-QR-01", 39980
rows = {"side": [], "ego": []}
for line in LOG.read_text(encoding="utf-8").splitlines():
    m = re.search(r"qr (side|ego) \d+ x \d+ (.*)$", line)
    rows[m.group(1)].append(dict(p.split("=", 1) for p in m.group(2).split() if "=" in p))
orig = [r for r in rows["side"] if r["loc"] == "1" and r["ok"] == "0"]
ego = [r for r in rows["ego"] if r["loc"] == "1" and r["step"] != "direct"]
for name, rs in (("orig", orig), ("EgoQR (adapted)", ego)):
    k = sum(r["text"] == PAYLOAD and int(r["side_us"]) <= BUDGET_US for r in rs)
    print("%-16s in-frame reads at 39.98 ms: %d/%d (%.1f%%)" % (name, k, len(rs), 100 * k / len(rs)))
rest = [r for r in orig if r["grid"] != "1"]
k = sum(r["net"] == "1" and r["text"] == PAYLOAD for r in rest)
print("ESPCN-orig reads after a failed upscale-and-binarize step: %d/%d (%.1f%%)" % (k, len(rest), 100 * k / len(rest)))
print("CPU inflation ratio logged by EgoQR, median: %.2f" % statistics.median(int(r["ratio100"]) / 100 for r in ego))
