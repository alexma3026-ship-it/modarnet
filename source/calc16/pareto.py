"""Pareto plot for table 1: board NPU time (rknn_run, INT8, 600 MHz) against
reads on the synthetic hard test set (541), zxing alone and after rectify.
INT8 simulator scores where they exist, else float. Writes results/pareto.png
and results/pareto.md."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results" / "table1"
# CPU baselines, board ms (calc12 / replay: bilinear 128->256 is 0.7 ms on the A55)
CPU = {"bilinear": 0.7}
# calc15: WeChat SR INT8 on the NPU, 224 input (447 output), not 128
EXTRA = {"wechat_sr": 33.6}
LABEL = {
    "calc11_espcn": "calc11 ESPCN", "espcn": "ESPCN*", "fsrcnn": "FSRCNN*", "edsr": "EDSR*",
    "imdn_rtc": "IMDN-RTC*", "esr": "eSR*", "qrcnn": "QRCNN*", "mosaic": "Mosaic-SR*",
    "lrsrn": "LRSRN*", "ours_l1_nocond_gain": "ours", "bilinear": "bilinear (CPU)",
    "wechat_sr": "WeChat SR (224 in)", "tanaka": "Tanaka*", "srcnn": "SRCNN*",
    "modcls": "module cls*", "ecbsr": "ECBSR*", "lenet": "bilinear+LENet*",
    "spanv2": "SPANV2*", "tsr": "TSR*", "spanv2_c8": "SPANV2-C8*", "tsr_c8": "TSR-C8*",
}
# RKNN 1.5 segfaults on cubic Resize; time the same graph with linear Resize
TIME_AS = {"srcnn": "srcnn_lin"}


def board_ms():
    out = dict(CPU)
    out.update(EXTRA)
    path = ROOT / "results" / "board_time.csv"
    for row in csv.DictReader(open(path, encoding="utf-8-sig")):
        out[row["entry"]] = int(row["run_us"]) / 1000.0
    for entry, alias in TIME_AS.items():
        if alias in out:
            out[entry] = out[alias]
    return out


def score(entry):
    for name in (entry + "_int8", entry):
        p = OUT / (name + ".json")
        if p.is_file():
            res = json.loads(p.read_text(encoding="utf-8"))
            syn = [s for s in res["synth"] if s["valid"]]
            return name, sum(s["zx"] for s in syn), sum(s.get("rect", 0) for s in syn)
    return None


def main():
    ms = board_ms()
    pts = []
    for entry, label in LABEL.items():
        if entry not in ms:
            continue
        sc = score(entry)
        if sc:
            pts.append((label, ms[entry], sc[1], sc[2], sc[0]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for ax, k, title in ((axes[0], 2, "zxing on the 256 output"), (axes[1], 3, "+ finder rectify")):
        for label, x, *ys, _n in pts:
            y = ys[k - 2]
            mine = label == "ours"
            ax.scatter([x], [y], s=60 if mine else 30, c="C3" if mine else "C0", zorder=3)
            ax.annotate(label, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=8)
        ax.axvline(40, color="grey", ls="--", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("board ms (rknn_run, INT8, NPU 600 MHz)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("reads / 541 synthetic hard crops")
    fig.suptitle("* retrained on the same hard set; dashed line: one 40 ms preview frame", fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "pareto.png", dpi=130)
    lines = ["| 网络 | 板上 ms | 合成 zxing | 合成拉正后 | 用的分数 |", "| --- | --- | --- | --- | --- |"]
    for label, x, a, b, n in sorted(pts, key=lambda p: p[1]):
        lines.append("| %s | %.1f | %d | %d | %s |" % (label, x, a, b, n))
    (ROOT / "results" / "pareto.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
