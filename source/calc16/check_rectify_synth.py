"""Rectify-then-zxing on the synthetic hard test outputs of one entry."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import check_bezel  # noqa: E402
import slot  # noqa: E402
from common import read_gray, write_pgm, zxing_many  # noqa: E402

entry = sys.argv[1]
res = json.loads((ROOT / "results" / "table1" / (entry + ".json")).read_text(encoding="utf-8"))
texts = slot.synth_payloads()
paths, base = [], []
for i, s in enumerate(res["synth"]):
    if not s["valid"]:
        continue
    img = read_gray(ROOT / "tmp" / "table1" / entry / ("s_%04d.pgm" % i))
    out, _f = check_bezel.rectify(img)
    p = ROOT / "tmp" / "rect_synth" / entry / ("s_%04d.pgm" % i)
    write_pgm(p, out)
    paths.append((p, texts[i]))
    base.append(s["zx"])
hits = zxing_many([p for p, _t in paths])
rect = [h["text"] == t for h, (_p, t) in zip(hits, paths)]
print(entry, "valid", len(paths), "zxing", sum(base), "rectified zxing", sum(rect),
      "either", sum(a or b for a, b in zip(base, rect)))
