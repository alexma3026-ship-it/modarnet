"""Fourth-corner search for version 1: keep zxing's top-left, top-right and
bottom-left symbol corners, move the extrapolated bottom-right corner over a
small window and keep the homography whose module-centre samples are most
bimodal. Pure numpy plus cv2.warpPerspective; meant to be ported to C."""
import cv2
import numpy as np

MODULES = 21
_UNIT = np.array([[0, 0], [MODULES, 0], [MODULES, MODULES], [0, MODULES]], np.float64)
_C = np.stack(np.meshgrid(np.arange(MODULES) + 0.5, np.arange(MODULES) + 0.5), -1).reshape(-1, 2)


def _homography(src, dst):
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _u, _s, vt = np.linalg.svd(np.array(a))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def _sample(img, h):
    p = np.c_[_C, np.ones(len(_C))] @ h.T
    x, y = p[:, 0] / p[:, 2], p[:, 1] / p[:, 2]
    x0 = np.clip(np.floor(x).astype(int), 0, img.shape[1] - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, img.shape[0] - 2)
    fx, fy = np.clip(x - x0, 0, 1), np.clip(y - y0, 0, 1)
    f = img.astype(np.float64)
    return (f[y0, x0] * (1 - fx) * (1 - fy) + f[y0, x0 + 1] * fx * (1 - fy)
            + f[y0 + 1, x0] * (1 - fx) * fy + f[y0 + 1, x0 + 1] * fx * fy)


def score(img, h):
    s = _sample(img, h)
    return float(np.abs(s - np.median(s)).mean())


def search(img, pos, reach=2.5, step=0.25):
    """pos: 4x2 symbol corners from zxing (TL, TR, BR, BL in symbol order).
    Returns the homography from module coordinates to image pixels."""
    pos = np.asarray(pos, np.float64)
    mod = np.linalg.norm(pos[1] - pos[0]) / MODULES
    best = None
    for dy in np.arange(-reach, reach + 1e-9, step):
        for dx in np.arange(-reach, reach + 1e-9, step):
            q = pos.copy()
            q[2] = pos[2] + np.array([dx, dy]) * mod
            h = _homography(_UNIT, q)
            sc = score(img, h)
            if best is None or sc > best[0]:
                best = (sc, h)
    return best[1]


def rectify(img, pos, pix=10, qz=4):
    h = search(img, pos)
    side = (MODULES + 2 * qz) * pix
    shift = np.array([[pix, 0, qz * pix], [0, pix, qz * pix], [0, 0, 1]], np.float64)
    m = shift @ np.linalg.inv(h)
    return cv2.warpPerspective(img, m, (side, side), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=255)
