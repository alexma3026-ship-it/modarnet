"""Published Mosaic-SR h5, threshold [0, 0], on hard_test and the 002 grid-fail frames.

The network is not retrained. Outputs are scored with zxing-cpp 2.3.0.
002 is also scored with the WeChat decoder. The border is kept: these 128
crops already fill the frame, unlike the padded BarBeR window.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent / "calc15")]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from common import PAYLOAD, read_gray, write_pgm, wsl_path, zxing_many  # noqa: E402
from evalkit import frames, wechat_reads  # noqa: E402
from qrdata import load  # noqa: E402
import slot  # noqa: E402

WSL_PY = "/root/tf214/bin/python"
H5 = ROOT.parent / "calc17" / "mosaic_h5.py"


def decode_count(imgs, texts):
    folder = ROOT / "tmp" / "public" / "h5"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, img in enumerate(imgs):
        path = folder / ("%04d.pgm" % i)
        write_pgm(path, np.ascontiguousarray(img))
        paths.append(path)
    hits = zxing_many(paths)
    return sum(h["text"] == t and t != "" for h, t in zip(hits, texts))


def main():
    data = load("hard_test")
    texts = slot.synth_payloads()
    rows = [r for r in frames() if r["set"] == "v002" and not r["grid"]]
    synth = [np.ascontiguousarray(g) for g in data["lr"]]
    real = [read_gray(r["crop"]) for r in rows]
    tmp = ROOT / "tmp" / "public"
    tmp.mkdir(parents=True, exist_ok=True)
    src = tmp / "h5_in.npz"
    dst = tmp / "h5_out.npz"
    np.savez_compressed(src, ld=np.stack(synth + real))
    proc = subprocess.run([
        "wsl", "-e", WSL_PY, wsl_path(H5),
        "crops=" + wsl_path(src), "out=" + wsl_path(dst)])
    if proc.returncode != 0 or not dst.is_file():
        raise SystemExit("h5 upscale failed")
    up = np.load(dst)["up"]
    n_synth = len(synth)
    valid = [i for i, t in enumerate(texts) if t]
    zx_synth = decode_count(up[valid], [texts[i] for i in valid])
    zx_real = decode_count(up[n_synth:], [PAYLOAD] * len(rows))
    wx = 0
    for img in up[n_synth:]:
        wx += wechat_reads(img)
    line = "| h5 [0, 0] 公开 | %d/%d | %d/%d | %d/%d |" % (
        zx_synth, len(valid), zx_real, len(rows), wx, len(rows))
    print(line, flush=True)
    out = ROOT / "results" / "public_h5.md"
    text = "\n".join([
        "# Mosaic-SR 官方 h5，不重训", "",
        "aggregate_model_7x7 第 0 折，阈值 [0, 0]，每块都走完。",
        "合成是 hard_test 里目标图能读的那些。002 是格子失败的帧。",
        "没有裁掉超分后的边，因为这批 128 裁块本身没有 BarBeR 的留边。", "",
        "| 网络 | 合成 zxing | 002 zxing | 002 微信 |",
        "| --- | --- | --- | --- |",
        line, ""])
    out.write_text(text, encoding="utf-8")
    pub = ROOT / "results" / "public_as_is.md"
    if pub.is_file():
        kept = [ln for ln in pub.read_text(encoding="utf-8").splitlines()
                if not ln.startswith("| h5 ")]
        kept.append(line)
        pub.write_text("\n".join(kept) + "\n", encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
