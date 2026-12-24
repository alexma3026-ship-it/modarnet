"""Is the stored quad aligned with the crop? Module errors when the bilinear
256 input is sampled at the true centres shifted by (dx, dy) pixels."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc15"))
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import otsu_mask  # noqa: E402
from qrdata import centers256, load, truth_bits  # noqa: E402

d = load(sys.argv[1] if len(sys.argv) > 1 else "hard_test")
n = 200
shifts = [-2, -1, -0.5, 0, 0.5, 1, 2]
err = np.zeros((len(shifts), len(shifts)))
for i in range(n):
    up = cv2.resize(d["lr"][i], (256, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    _b, t = otsu_mask(up.astype(np.uint8))
    cen = centers256(d["quad"][i].astype(np.float64))
    bits = truth_bits(d["grid"][i]).astype(bool)
    for a, dy in enumerate(shifts):
        for b, dx in enumerate(shifts):
            v = cv2.remap(up, cen[..., 0] + dx, cen[..., 1] + dy, cv2.INTER_LINEAR)
            err[a, b] += ((v <= t) != bits).sum()
print("rows dy, cols dx:", shifts)
print(np.round(err / n, 1))
