"""Self check of qrdecode: clean symbols, flipped codewords, erasures."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import qrdecode  # noqa: E402
import qrmap  # noqa: E402
from qrdata import random_grid, truth_bits  # noqa: E402
from turntable2 import payload_grid  # noqa: E402


def main():
    rng = random.Random(0)
    nrng = np.random.default_rng(0)
    bits = truth_bits(payload_grid()).astype(float)
    print("fixed payload:", qrdecode.decode(bits))
    ok = 0
    for _ in range(200):
        payload, grid = random_grid(rng)
        text, _f = qrdecode.decode(truth_bits(grid).astype(float))
        ok += text == payload
    print("random clean 200 ->", ok)
    for flips in range(0, 12):
        plain = soft = 0
        for t in range(40):
            payload, grid = random_grid(rng)
            b = truth_bits(grid).astype(float)
            prob = np.where(b > 0, 0.9, 0.1)
            picks = nrng.choice(qrmap.CODEWORDS, flips, replace=False)
            for k in picks:
                sel = qrmap.CW == k
                prob[sel] = np.where(b[sel] > 0, 0.45, 0.55)
            hard = np.where(prob > 0.5, 0.9, 0.1)
            plain += qrdecode.decode(hard, max_erase=0)[0] == payload
            soft += qrdecode.decode(prob)[0] == payload
        print("flipped %2d codewords (marked uncertain): hard %2d/40  erasure %2d/40"
              % (flips, plain, soft))


if __name__ == "__main__":
    main()
