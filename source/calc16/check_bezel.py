"""Hypothesis check: zxing fails on network outputs because of what lies
outside the symbol (phone bezel). Paint everything beyond the detected symbol
plus one module white and decode again."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import slot  # noqa: E402
from common import PAYLOAD, read_gray, write_pgm, zxing_many  # noqa: E402


def whiten(img):
    quad, found = slot.symbol_corners(img)
    if not found:
        return img, False
    c = quad.mean(0)
    grown = c + (quad - c) * (23.0 / 21.0)
    mask = np.zeros_like(img)
    cv2.fillConvexPoly(mask, np.round(grown).astype(np.int32), 255)
    return np.where(mask > 0, img, 255).astype(np.uint8), True


def rectify(img):
    """Warp the detected symbol to a frontal 21-module square, 10 px per module,
    with a 4-module white quiet zone."""
    quad, found = slot.symbol_corners(img)
    if not found:
        return img, False
    pix, qz = 10, 4
    side = (21 + 2 * qz) * pix
    a, b = qz * pix, (qz + 21) * pix
    dst = np.array([[a, a], [b, a], [b, b], [a, b]], np.float32)
    if AFFINE:
        m = cv2.getAffineTransform(quad[[0, 1, 3]].astype(np.float32), dst[[0, 1, 3]])
        out = cv2.warpAffine(img, m, (side, side), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        return out, True
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    out = cv2.warpPerspective(img, m, (side, side), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return out, True


AFFINE = False


def main():
    entry = sys.argv[1] if len(sys.argv) > 1 else "ours"
    global whiten, AFFINE
    if len(sys.argv) > 2 and sys.argv[2] in ("rectify", "affine"):
        whiten = rectify
        AFFINE = sys.argv[2] == "affine"
    res = json.loads((ROOT / "results" / "table1" / (entry + ".json")).read_text(encoding="utf-8"))
    rows = [r for r in res["rows"] if not r["grid"]]
    paths, found = [], []
    for r in rows:
        img = read_gray(ROOT / "tmp" / "out" / entry / (r["stem"] + ".pgm"))
        w, f = whiten(img)
        p = ROOT / "tmp" / "bezel" / entry / (r["stem"] + ".pgm")
        write_pgm(p, w)
        paths.append(p)
        found.append(f)
    hits = zxing_many(paths)
    for tag in ("v003", "v002", "calc10"):
        idx = [i for i, r in enumerate(rows) if r["set"] == tag]
        print(tag, len(idx), "zxing", sum(rows[i]["zx"] for i in idx),
              "whitened zxing", sum(hits[i]["text"] == PAYLOAD for i in idx),
              "corners found", sum(found[i] for i in idx))


if __name__ == "__main__":
    main()
