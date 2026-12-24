"""Perspective of a version 1 symbol from its three finder patterns alone.

Version 1 has no alignment pattern, so zxing-cpp extrapolates the fourth corner
from the three finder centres (a parallelogram), which fails under keystone.
Here the 12 outer corners of the finders, whose module coordinates are fixed,
give a least-squares homography directly. Only cv2 and numpy, so the same file
runs on the board.
"""
import cv2
import numpy as np

MODULES = 21
_IDEAL = {
    "tl": [(0, 0), (7, 0), (7, 7), (0, 7)],
    "tr": [(14, 0), (21, 0), (21, 7), (14, 7)],
    "bl": [(0, 14), (7, 14), (7, 21), (0, 21)],
}
_CENTRE = {"tl": (3.5, 3.5), "tr": (17.5, 3.5), "bl": (3.5, 17.5)}


def _candidates(binary):
    """Dark contours with a child that has a child (the 7-5-3 ring), as quads."""
    contours, hier = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    out = []
    for i, c in enumerate(contours):
        child = hier[i][2]
        if child < 0 or hier[child][2] < 0:
            continue
        area = cv2.contourArea(c)
        if area < 30:
            continue
        peri = cv2.arcLength(c, True)
        quad = cv2.approxPolyDP(c, 0.08 * peri, True).reshape(-1, 2)
        if len(quad) != 4:
            quad = cv2.boxPoints(cv2.minAreaRect(c))
        out.append((area, quad.astype(np.float64)))
    return out


def homography(img):
    """Homography from module coordinates (0..21) to image pixels. Returns
    (H, found)."""
    _t, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    cands = _candidates(binary)
    if len(cands) < 3:
        return None, False
    best = None
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            for k in range(j + 1, len(cands)):
                trio = [cands[i], cands[j], cands[k]]
                areas = [a for a, _q in trio]
                spread = max(areas) / min(areas)
                if spread > 3.0:
                    continue
                cen = [q.mean(0) for _a, q in trio]
                for t in range(3):
                    o = [x for x in range(3) if x != t]
                    v1, v2 = cen[o[0]] - cen[t], cen[o[1]] - cen[t]
                    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    if min(n1, n2) < 1e-6:
                        continue
                    cos = abs(float(v1 @ v2) / (n1 * n2))
                    score = cos + abs(np.log(n1 / n2)) + 0.1 * np.log(spread)
                    if best is None or score < best[0]:
                        cross = v1[0] * v2[1] - v1[1] * v2[0]
                        tr, bl = (o[0], o[1]) if cross > 0 else (o[1], o[0])
                        best = (score, {"tl": trio[t][1], "tr": trio[tr][1], "bl": trio[bl][1]},
                                {"tl": cen[t], "tr": cen[tr], "bl": cen[bl]})
    if best is None or best[0] > 0.6:
        return None, False
    _s, quads, cens = best
    ctr = np.array([_CENTRE[n] for n in ("tl", "tr", "bl")], np.float32)
    img_c = np.array([cens[n] for n in ("tl", "tr", "bl")], np.float32)
    to_mod = cv2.getAffineTransform(img_c, ctr)
    src, dst = [], []
    for name, quad in quads.items():
        mod = cv2.transform(quad.reshape(-1, 1, 2).astype(np.float32), to_mod).reshape(-1, 2)
        ideal = np.array(_IDEAL[name], np.float64)
        for p, m in zip(quad, mod):
            d = np.linalg.norm(ideal - m, axis=1)
            if d.min() < 2.0:
                src.append(ideal[d.argmin()])
                dst.append(p)
    if len(src) < 8:
        return None, False
    h, _mask = cv2.findHomography(np.array(src, np.float32), np.array(dst, np.float32), 0)
    return h, h is not None


def rectify(img, pix=10, qz=4):
    """Warp the symbol to a frontal square, pix per module, qz-module white quiet
    zone. Returns (image, found); the input comes back unchanged if not found."""
    h, found = homography(img)
    if not found:
        return img, False
    side = (MODULES + 2 * qz) * pix
    shift = np.array([[pix, 0, qz * pix], [0, pix, qz * pix], [0, 0, 1]], np.float64)
    m = shift @ np.linalg.inv(h)
    out = cv2.warpPerspective(img, m, (side, side), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return out, True
