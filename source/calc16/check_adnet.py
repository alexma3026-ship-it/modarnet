"""Sanity check of the public LENet weights on ADNet's own QR test set (150
motion-blurred codes, versions 7 to 22, 410 px): decode rate of the input and
of LENet's output, with zxing-cpp and the WeChat decoder (no networks).
The payloads are unknown, so a read is any non-empty text."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import nets  # noqa: E402
from common import write_pgm, zxing_many  # noqa: E402

TEST = ROOT.parent / "qr_research" / "ext" / "ADNet" / "datasets" / "test" / "test_input _150"


def wechat_reads(paths):
    det = cv2.wechat_qrcode_WeChatQRCode("", "", "", "")
    out = []
    for p in paths:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        texts, _ = det.detectAndDecode(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        out.append(any(t for t in texts))
    return out


def main():
    files = sorted(TEST.glob("*.png"))
    body = nets.lenet(pretrained=True).body.eval()
    tmp = ROOT / "tmp" / "adnet"
    src, dst = [], []
    for f in files:
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        a = tmp / "in" / (f.stem + ".pgm")
        write_pgm(a, gray)
        h, w = gray.shape
        padded = cv2.copyMakeBorder(gray, 0, -h % 8, 0, -w % 8, cv2.BORDER_REFLECT)
        x = torch.from_numpy(padded).float().div(255)[None, None].repeat(1, 3, 1, 1)
        with torch.no_grad():
            y = body(x)[0].mean(0).clamp(0, 1).mul(255).round().byte().numpy()[:h, :w]
        b = tmp / "lenet" / (f.stem + ".pgm")
        write_pgm(b, y)
        src.append(a)
        dst.append(b)
    for name, paths in (("input", src), ("lenet", dst)):
        zx = sum(bool(h["text"]) for h in zxing_many(paths))
        wx = sum(wechat_reads(paths))
        print("%s n=%d zxing %d wechat %d" % (name, len(paths), zx, wx), flush=True)


if __name__ == "__main__":
    main()
