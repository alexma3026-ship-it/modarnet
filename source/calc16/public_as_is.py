"""Published Mosaic-SR weights, not retrained, on the table-1 sets.

.pt files are the comparison models from their release. The h5 is their own
aggregate model at threshold [0, 0]. Synthetic scores use hard_test (128 crops,
541 with a readable target). Real scores use the same 002 grid-fail frames as
table 1. The ruler is zxing-cpp 2.3.0.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent / "calc15"), str(ROOT.parent / "calc17")]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import barber_official  # noqa: E402
from common import PAYLOAD, read_gray, write_pgm, zxing_many  # noqa: E402
from evalkit import frames, wechat_reads  # noqa: E402
from table1 import synth_scores  # noqa: E402

NAMES = ["ecbsr_M4C8", "imdn_rtc", "espcn"]


def pt_fn(name):
    path = barber_official.MODELS / ("%s_s0.0-r1.0_0.pt" % name)
    model = torch.load(path, map_location="cpu", weights_only=False)
    model.eval()
    for mod in model.modules():
        if getattr(mod, "device", None) is not None:
            mod.device = torch.device("cpu")

    def run(gray, side=None):
        x = torch.from_numpy(np.ascontiguousarray(gray).astype(np.float32) / 255.0)[None, None]
        with torch.no_grad():
            out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        return (out[0, 0].clamp(0, 1).numpy() * 255).round().astype(np.uint8)

    return run


def v002_grid_fail():
    return [r for r in frames() if r["set"] == "v002" and not r["grid"]]


def score_real(name, fn, rows):
    folder = ROOT / "tmp" / "public" / name
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for row in rows:
        path = folder / (row["stem"] + ".pgm")
        write_pgm(path, fn(read_gray(row["crop"]), row["side"]))
        paths.append(path)
    hits = zxing_many(paths)
    zx = sum(h["text"] == PAYLOAD for h in hits)
    wx = 0
    for path in paths:
        wx += wechat_reads(read_gray(path))
    return zx, wx, len(rows)


def main():
    torch.set_num_threads(2)
    names = sys.argv[1:] or NAMES
    rows = v002_grid_fail()
    lines = ["# 公开权重原样，不重训", "",
             "Mosaic-SR 发布的第 0 折 `.pt`，直接在 hard_test 和 002 上跑。",
             "合成列是目标图能读的那张上 zxing 对上原文。002 是格子失败的帧。", ""]
    lines.append("| 网络 | 合成 zxing | 002 zxing | 002 微信 |")
    lines.append("| --- | --- | --- | --- |")
    for name in names:
        fn = pt_fn(name)
        synth = synth_scores("public_" + name, fn)
        valid = [r for r in synth if r["valid"]]
        zx = sum(r["zx"] for r in valid)
        real_zx, real_wx, n = score_real(name, fn, rows)
        lines.append("| %s 公开 | %d/%d | %d/%d | %d/%d |" % (
            name, zx, len(valid), real_zx, n, real_wx, n))
        print(lines[-1], flush=True)
    out = ROOT / "results" / "public_as_is.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
