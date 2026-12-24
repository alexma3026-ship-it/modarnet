"""Synthetic hard test: module errors at true centres vs zxing reads, for
bilinear and one trained net."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import qrmap  # noqa: E402
import table1  # noqa: E402
from common import otsu_mask, read_gray  # noqa: E402
from qrdata import centers256, load, truth_bits  # noqa: E402


def errs(img, cen, bits):
    _b, t = otsu_mask(img)
    v = cv2.remap(img.astype(np.float32), cen[..., 0], cen[..., 1], cv2.INTER_LINEAR)
    wrong = (v <= t) != bits
    return int(wrong.sum()), int(qrmap.codeword_errors(wrong).sum())


def main():
    entry = sys.argv[1]
    d = load("hard_test")
    res = {e: json.loads((table1.OUT / (e + ".json")).read_text(encoding="utf-8"))
           for e in ("bilinear", entry)}
    rows = []
    for i in range(len(d["lr"])):
        if not res["bilinear"]["synth"][i]["valid"]:
            continue
        cen = centers256(d["quad"][i].astype(np.float64))
        bits = truth_bits(d["grid"][i]).astype(bool)
        r = {}
        for e in res:
            img = read_gray(ROOT / "tmp" / "table1" / e / ("s_%04d.pgm" % i))
            r[e] = errs(img, cen, bits) + (res[e]["synth"][i]["zx"],)
        rows.append(r)
    for e in res:
        m = np.array([r[e][0] for r in rows])
        c = np.array([r[e][1] for r in rows])
        z = np.array([r[e][2] for r in rows])
        print("%-12s modules med %.1f  codewords med %.1f  cw<=5 %d  zxing %d  "
              "zxing among cw<=5 %d" % (e, np.median(m), np.median(c), (c <= 5).sum(), z.sum(),
                                         z[c <= 5].sum()))


if __name__ == "__main__":
    main()
