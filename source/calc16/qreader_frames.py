"""QReader on the 145 full frames exported to tmp/t2/frames.

Run with the isolated interpreter in calc17/tmp/qreader_venv, so its OpenCV
does not replace the one used by the rest of the project. Success is the
text RK3568-QR-01.
"""
import json
import os
import sys
from pathlib import Path

import cv2

_zbar = Path(sys.prefix) / "Lib" / "site-packages" / "pyzbar"
if hasattr(os, "add_dll_directory") and _zbar.is_dir():
    os.add_dll_directory(str(_zbar))
from qreader import QReader

ROOT = Path(__file__).resolve().parent
PAYLOAD = "RK3568-QR-01"


def main():
    meta = json.loads((ROOT / "tmp" / "t2" / "frames.json").read_text(encoding="utf-8"))
    reader = QReader()
    counts = {"v003": [0, 0], "v002": [0, 0]}
    for row in meta:
        image = cv2.imread(str(ROOT / "tmp" / "t2" / "frames" / ("%03d.png" % row["i"])))
        decoded = reader.detect_and_decode(image)
        texts = decoded if isinstance(decoded, (list, tuple)) else [decoded]
        ok = int(any(t == PAYLOAD for t in texts if t))
        cell = counts[row["set"]]
        cell[1] += 1
        cell[0] += ok
        print(row["set"], row["file"], ok, flush=True)
    print("qreader v003 %d/%d v002 %d/%d" % (
        counts["v003"][0], counts["v003"][1], counts["v002"][0], counts["v002"][1]), flush=True)


if __name__ == "__main__":
    main()
