"""Export the two replay-fail frames and count codeword errors after rectify.

Inputs are the existing 128 crops. The paper's rectify step sees the bilinear
x2 of that crop. Classification uses version-1 codeword errors against
RK3568-QR-01 (ECC M and H, both polarities; the closer one is kept).

  python t14_frames.py
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "calc11"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "calc15"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import qrcode  # noqa: E402

from common import bilinear_256, read_gray, write_pgm  # noqa: E402
from qrmap import codeword_errors  # noqa: E402
from train_qr import module_grid  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "t14"
DUMP = ROOT / "c" / "rect_dump_pc"
PIPE = ROOT.parent / "calc18" / "qr_pipe_pc_log"
PAYLOAD = "RK3568-QR-01"
PIX = 10
QZ = 4
STEMS = ("v002_f0053", "v002_f0056")


def wsl(path):
    text = Path(path).resolve().as_posix()
    return "/mnt/%s%s" % (text[0].lower(), text[2:])


def truth(ecc):
    grid = module_grid(PAYLOAD, ecc)
    return grid[4:-4, 4:-4] < 128


def module_dark(image):
    dark = np.zeros((21, 21), bool)
    for r in range(21):
        for c in range(21):
            y = (QZ + r) * PIX + PIX // 2
            x = (QZ + c) * PIX + PIX // 2
            block = image[y - 2:y + 3, x - 2:x + 3]
            dark[r, c] = int((block < 128).sum()) >= (block.size // 2)
    return dark


def count_errors(image):
    dark = module_dark(image)
    best = None
    for ecc in (qrcode.constants.ERROR_CORRECT_M, qrcode.constants.ERROR_CORRECT_H):
        bits = truth(ecc)
        for flip in (False, True):
            wrong = codeword_errors(dark != (bits if not flip else ~bits))
            n = int(wrong.sum())
            name = "%s%s" % ("H" if ecc == qrcode.constants.ERROR_CORRECT_H else "M",
                             " 反相" if flip else "")
            if best is None or n < best[0]:
                best = (n, name)
    return best


def rectify(src, dst):
    proc = subprocess.run(
        ["wsl", "-u", "root", wsl(DUMP), wsl(src), wsl(dst)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    line = (proc.stdout or "") + (proc.stderr or "")
    return "found=1" in line.replace("\x00", ""), line.replace("\x00", "").strip()


def zxing(path):
    proc = subprocess.run(
        ["wsl", "-u", "root", wsl(PIPE), "--one", wsl(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    text = ""
    for line in proc.stdout.replace("\x00", "").splitlines():
        if " text=" in line:
            text = line.split(" text=", 1)[1]
    return "" if text == "-" else text


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 002 上仍读不出的两帧",
        "",
        "裁块是 frames.json 里已有的 128 图。拉正输入是这块裁块的双线性 256，和回放里「双线性加拉正」同一路。",
        "错码字按 RK3568-QR-01 的版本 1 模块比对，纠错 M 和 H、正相反相里取更少的一种。界是 5 个：不超过 5 个硬判决还能读，再多就是信息不够。",
        "",
    ]
    for stem in STEMS:
        crop = ROOT / "tmp" / "crop" / ("%s.pgm" % stem)
        crop_out = OUT / ("%s_crop.pgm" % stem)
        bi = OUT / ("%s_bilinear.pgm" % stem)
        rect = OUT / ("%s_rect.pgm" % stem)
        write_pgm(crop_out, read_gray(crop))
        write_pgm(bi, bilinear_256(read_gray(crop)))
        found, log = rectify(bi, rect)
        lines.append("## %s" % stem)
        lines.append("")
        if not found:
            lines.append("拉正没有找到三个定位方块（found=0）。归类：找不到方块。")
            lines.append("")
            lines.append("工具输出：%s" % (log or "没拿到"))
            lines.append("")
            continue
        n, how = count_errors(read_gray(rect))
        got = zxing(rect)
        if n <= 5:
            kind = "错码字不超过 5，硬判决预算内"
        else:
            kind = "错码字 %d 个，超过 5，裁块里信息不够" % n
        lines.append("拉正找到了方块。和 %s 比，错码字 %d 个。%s。" % (how, n, kind))
        lines.append("拉正图再交给 zxing-cpp 2.3.0，原文是 %s。" % (got or "空"))
        lines.append("")
    (OUT / "t14.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
