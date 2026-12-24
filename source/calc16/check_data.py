"""Contact sheet per set: 128 crop, rebuilt 256 target, and module centres."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from qrdata import centers256, load, target  # noqa: E402

RESULTS = ROOT / "results"


def sheet(name, count=6):
    d = load(name)
    rng = np.random.default_rng(0)
    rows = []
    for i in rng.choice(len(d["lr"]), count, replace=False):
        lr = cv2.resize(d["lr"][i], (256, 256), interpolation=cv2.INTER_NEAREST)
        hr = target(d["grid"][i], d["quad"][i].astype(np.float64))
        over = cv2.cvtColor(lr, cv2.COLOR_GRAY2BGR)
        for x, y in centers256(d["quad"][i].astype(np.float64)).reshape(-1, 2):
            cv2.circle(over, (int(round(x)), int(round(y))), 1, (0, 0, 255), -1)
        rows.append(np.hstack([over, cv2.cvtColor(hr, cv2.COLOR_GRAY2BGR)]))
    cv2.imwrite(str(RESULTS / ("data_%s.png" % name)), np.vstack(rows[:3]) if count <= 3
                else np.hstack([np.vstack(rows[: count // 2]), np.vstack(rows[count // 2:])]))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        sheet(name)
