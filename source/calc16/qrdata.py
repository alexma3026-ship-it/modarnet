"""Shared pieces for the generated training sets.

A sample is the 128 crop the preview side path would see, the module grid
(29x29 with quiet zone, version 1) and the symbol's corner quad in 256 output
coordinates. The 256 target and the module centres are rebuilt from the quad,
so the sets stay small on disk.
"""
import random
import string
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc11"))
from train_qr import ECCS, module_grid  # noqa: E402

from turntable2 import BORDER, CELL, module_centers  # noqa: E402

DATA = ROOT / "data"
MODULES = 21
ALPHABET = string.ascii_uppercase + string.digits
OUT = 256


def random_payload(rng):
    """Version 1 only: M holds up to 20 alphanumerics, H up to 10."""
    if rng.random() < 0.8:
        return "".join(rng.choice(ALPHABET) for _ in range(rng.randint(8, 14))), ECCS[0]
    return "".join(rng.choice(ALPHABET) for _ in range(rng.randint(6, 10))), ECCS[1]


def random_grid(rng):
    while True:
        payload, ecc = random_payload(rng)
        grid = module_grid(payload, ecc)
        if grid.shape[0] == MODULES + 2 * BORDER:
            return payload, grid


def quad_into_crop(quad, box, size=OUT):
    x0, y0, x1, y1 = box
    q = np.asarray(quad, np.float64)
    out = np.empty_like(q)
    out[:, 0] = (q[:, 0] + 0.5 - x0) * size / max(x1 - x0, 1) - 0.5
    out[:, 1] = (q[:, 1] + 0.5 - y0) * size / max(y1 - y0, 1) - 0.5
    return out


def target(grid, quad256, size=OUT):
    """Binary sharp code warped to where the symbol sits in the output."""
    sharp = cv2.resize(grid, (grid.shape[1] * CELL, grid.shape[0] * CELL),
                       interpolation=cv2.INTER_NEAREST)
    a = BORDER * CELL
    b = (BORDER + MODULES) * CELL
    src = np.array([[a, a], [b, a], [b, b], [a, b]], np.float32)
    matrix = cv2.getPerspectiveTransform(src, np.asarray(quad256, np.float32))
    out = cv2.warpPerspective(sharp, matrix, (size, size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return np.where(out > 127, 255, 0).astype(np.uint8)


def truth_bits(grid):
    """1 where the module is dark, 21x21."""
    return (grid[BORDER:-BORDER, BORDER:-BORDER] < 128).astype(np.uint8)


def centers256(quad256):
    return module_centers(quad256, MODULES).astype(np.float32)


def load(name):
    path = DATA / (name + ".npz")
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


class QRSet(torch.utils.data.Dataset):
    """Yields (lr 1x128x128, hr 1x256x256, centres 21x21x2 in 256 px, bits 21x21,
    zxing box side in preview pixels)."""

    def __init__(self, name, flip=True, gain=0.0):
        """gain > 0: with probability gain, scale the input by U(0.25, 1) and add
        U(0, 20), for dim screens that the 003 calibration does not cover."""
        d = load(name)
        self.gain = gain
        self.lr = d["lr"]
        self.grid = d["grid"]
        self.quad = d["quad"]
        side = d.get("side", np.full(len(self.lr), -1, np.float32))
        self.side = np.where(np.isfinite(side) & (side > 0), side, 128.0).astype(np.float32)
        self.flip = flip

    def __len__(self):
        return len(self.lr)

    def __getitem__(self, i):
        lr = self.lr[i]
        grid = self.grid[i]
        quad = self.quad[i].astype(np.float64)
        hr = target(grid, quad)
        cen = centers256(quad)
        bits = truth_bits(grid)
        if self.flip and random.random() < 0.5:
            lr = lr[:, ::-1]
            hr = hr[:, ::-1]
            cen = cen[:, ::-1].copy()
            cen[..., 0] = OUT - 1 - cen[..., 0]
            bits = bits[:, ::-1]
        if self.gain and random.random() < self.gain:
            lr = np.clip(lr * random.uniform(0.25, 1.0) + random.uniform(0, 20), 0, 255)
            lr = np.round(lr).astype(np.uint8)
        return (torch.from_numpy(np.ascontiguousarray(lr)).float().div(255).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(hr)).float().div(255).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(cen)),
                torch.from_numpy(np.ascontiguousarray(bits)).float(),
                torch.tensor(float(self.side[i])))
