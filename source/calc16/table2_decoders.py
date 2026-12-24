"""Table 2 decoders on the same 145 located, direct-fail frames.

zxing-cpp 2.3.0, ZBar, OpenCV QRCodeDetector, QRCodeDetectorAruco,
WeChat's open decoder with and without its own detector. QReader is included
when the package is installed. Success is the text RK3568-QR-01.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent / "calc15")]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from common import PAYLOAD, read_gray, zxing_many, write_pgm  # noqa: E402
from evalkit import frames  # noqa: E402
from run_real import file_list, wechat_detector  # noqa: E402


def index_files():
    found = {}
    for tag, paths in file_list():
        for path in paths:
            found[(tag, path.name)] = path
    return found


def to_wsl(path):
    text = Path(path).resolve().as_posix()
    return "/mnt/%s%s" % (text[0].lower(), text[2:])


def zbar_many(grays, payload):
    import subprocess
    pack = ROOT / "tmp" / "t2" / "zbar.npz"
    pack.parent.mkdir(parents=True, exist_ok=True)
    np.savez(pack, **{str(i): np.ascontiguousarray(g) for i, g in enumerate(grays)})
    script = r"""
import sys
import numpy as np
from pyzbar.pyzbar import decode
data = np.load(sys.argv[1])
want = sys.argv[2]
for key in sorted(data.files, key=int):
    ts = [d.data.decode('utf-8', 'replace') for d in decode(np.ascontiguousarray(data[key]))]
    print(1 if len(ts) == 1 and ts[0] == want else 0)
"""
    proc = subprocess.run(
        ["wsl", "-e", "python3", "-c", script, to_wsl(pack), payload],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SystemExit(proc.stderr)
    got = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line in ("0", "1"):
            got.append(int(line))
    if len(got) != len(grays):
        raise SystemExit("zbar returned %d lines for %d images\n%s" % (len(got), len(grays), proc.stdout[-400:]))
    return got


def main():
    files = index_files()
    rows = [r for r in frames() if r["set"] in ("v003", "v002")]
    tmp = ROOT / "tmp" / "t2"
    tmp.mkdir(parents=True, exist_ok=True)
    paths = []
    grays = []
    for row in rows:
        path = files[(row["set"], row["file"])]
        gray = read_gray(path)
        grays.append(gray)
        pgm = tmp / (row["stem"] + ".pgm")
        write_pgm(pgm, gray)
        paths.append(pgm)
    zx = zxing_many(paths)
    zb = zbar_many(grays, PAYLOAD)
    det = cv2.QRCodeDetector()
    aruco = cv2.QRCodeDetectorAruco()
    wx_plain = cv2.wechat_qrcode_WeChatQRCode("", "", "", "")
    wx_full = wechat_detector()
    qreader = None
    try:
        from qreader import QReader
        qreader = QReader()
    except Exception as exc:
        print("qreader unavailable", exc, flush=True)

    counts = {s: {} for s in ("v003", "v002")}
    names = ["zxing", "zbar", "opencv", "aruco", "wechat_plain", "wechat_full"]
    if qreader is not None:
        names.append("qreader")
    for name in names:
        for s in counts:
            counts[s][name] = [0, 0]
    for i, (row, gray, hit) in enumerate(zip(rows, grays, zx)):
        cell = counts[row["set"]]
        color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        got = {
            "zxing": int(hit["text"] == PAYLOAD),
            "zbar": zb[i],
            "opencv": int(det.detectAndDecode(gray)[0] == PAYLOAD),
            "aruco": int(aruco.detectAndDecode(gray)[0] == PAYLOAD),
            "wechat_plain": int(any(t == PAYLOAD for t in wx_plain.detectAndDecode(color)[0])),
            "wechat_full": int(any(t == PAYLOAD for t in wx_full.detectAndDecode(color)[0])),
        }
        if qreader is not None:
            decoded = qreader.detect_and_decode(color)
            texts = decoded if isinstance(decoded, (list, tuple)) else [decoded]
            got["qreader"] = int(any(t == PAYLOAD for t in texts if t))
        for name, ok in got.items():
            cell[name][1] += 1
            cell[name][0] += ok
        print(row["stem"], flush=True)
    lines = ["# 表 2：同一批定位到且直接失败的帧", "",
             "003 和 002 里 zxing 找到方块、直接解码失败的帧，和 evalkit 的名单相同。",
             "成功是原文等于 RK3568-QR-01。", "",
             "| 解码器 | 003 | 002 |", "| --- | --- | --- |"]
    for name in names:
        lines.append("| %s | %d/%d | %d/%d |" % (
            name, counts["v003"][name][0], counts["v003"][name][1],
            counts["v002"][name][0], counts["v002"][name][1]))
    out = ROOT / "results" / "table2_decoders.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
