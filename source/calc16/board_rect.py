"""On the board: time the rectify step on the 256 outputs.

Usage: board_rect.py DIR [repeat] [threads] [mode]. mode "fh" (default) is
finders.rectify; "cv" is OpenCV's QRCodeDetector corners plus a perspective
warp, as slot.rectify. Prints CSV,name,found,locate_ms,warp_ms.
"""
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import finders  # noqa: E402

MODULES, PIX, QZ, PAD = 21, 10, 4, 32
SIDE = (MODULES + 2 * QZ) * PIX
A, B = QZ * PIX, (QZ + MODULES) * PIX
DST = np.array([[A, A], [B, A], [B, B], [A, B]], np.float32)
SHIFT = np.array([[PIX, 0, QZ * PIX], [0, PIX, QZ * PIX], [0, 0, 1]], np.float64)


def locate_cv(det, img):
    padded = cv2.copyMakeBorder(img, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=255)
    ok, pts = det.detect(padded)
    if not ok or pts is None:
        return None
    quad = pts.reshape(4, 2).astype(np.float32) - PAD
    return cv2.getPerspectiveTransform(quad, DST)


def locate_fh(_det, img):
    h, found = finders.homography(img)
    return SHIFT @ np.linalg.inv(h) if found else None


def main():
    folder = sys.argv[1]
    repeat = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    cv2.setNumThreads(int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    locate = locate_cv if (len(sys.argv) > 4 and sys.argv[4] == "cv") else locate_fh
    det = cv2.QRCodeDetector()
    for name in sorted(os.listdir(folder)):
        img = cv2.imread(os.path.join(folder, name), cv2.IMREAD_GRAYSCALE)
        best_l = best_w = None
        found = 0
        for _ in range(repeat):
            t0 = time.perf_counter()
            m = locate(det, img)
            t1 = time.perf_counter()
            found = int(m is not None)
            if found:
                cv2.warpPerspective(img, m, (SIDE, SIDE), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=255)
            t2 = time.perf_counter()
            loc, w = (t1 - t0) * 1000.0, (t2 - t1) * 1000.0
            best_l = loc if best_l is None else min(best_l, loc)
            best_w = w if best_w is None else min(best_w, w)
        print("CSV,%s,%d,%.2f,%.2f" % (name, found, best_l, best_w), flush=True)


if __name__ == "__main__":
    main()
