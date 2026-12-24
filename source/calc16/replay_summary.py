"""Summarise results/replay_<model>.csv (board_replay.ps1).

Per set and mode, over located direct-fail frames: reads (mean and range over
repeats), reads within 40 ms from frame start, latency, and in measure mode
which step reads on its own."""
import csv
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
PAYLOAD = "RK3568-QR-01"
BUDGET_US = 40_000


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "ours_l1_nocond"
    rows = list(csv.DictReader(open(ROOT / "results" / ("replay_%s.csv" % model), encoding="utf-8-sig")))
    lines = ["# 板上回放：%s" % model, "",
             "格子失败以后的几步放在存下的预览帧上，在板上跑（`c/replay.cpp`，NPU 锁 600 MHz），"
             "每组 %d 次。帧名单同 evalkit：003 48 帧、002 97 帧，都是定位到、直接失败的帧。" %
             len({r["rep"] for r in rows}), "",
             "| 帧 | 做法 | 读出 | 40 ms 内 | 耗时中位 ms | p90 ms | 最长 ms |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for s in ("v003", "v002"):
        for mode in ("seq", "par"):
            part = [r for r in rows if r["set"] == s and r["mode"] == mode and r["loc"] == "1" and r["ok"] == "0"]
            reps = sorted({r["rep"] for r in part})
            reads, fast, lat = [], [], []
            for rep in reps:
                x = [r for r in part if r["rep"] == rep]
                reads.append(sum(r["text"] == PAYLOAD for r in x))
                fast.append(sum(r["text"] == PAYLOAD and 0 <= int(r["first_us"]) <= BUDGET_US for r in x))
                lat += [int(r["side_us"]) for r in x]
            n = len(part) // max(len(reps), 1)
            lat.sort()
            lines.append("| %s | %s | %.1f (%d-%d) / %d | %.1f | %.1f | %.1f | %.1f |" % (
                s, mode, st.mean(reads), min(reads), max(reads), n, st.mean(fast),
                lat[len(lat) // 2] / 1000, lat[int(0.9 * len(lat))] / 1000, lat[-1] / 1000))
    lines += ["", "measure：每帧所有步都跑，各步单独能否读出（第 1 次）和单步耗时中位（ms）。", "",
              "| 帧 | n | 格子 | 双线性 | 双线性+拉正 | 网络 | 网络+拉正 | 任一 | 格子 ms | 双线性 ms | 拉正 ms | NPU ms | 网络后 zxing ms |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in ("v003", "v002"):
        x = [r for r in rows if r["set"] == s and r["mode"] == "measure" and r["rep"] == "1"
             and r["loc"] == "1" and r["ok"] == "0"]
        ok = lambda k: sum(r[k] == "1" for r in x)  # noqa: E731
        anyok = sum(any(r[k] == "1" for k in ("grid", "bi", "birect", "net", "netrect")) for r in x)
        med = lambda k: st.median(int(r[k]) for r in x if int(r[k]) >= 0) / 1000  # noqa: E731
        lines.append("| %s | %d | %d | %d | %d | %d | %d | %d | %.1f | %.1f | %.1f | %.1f | %.1f |" % (
            s, len(x), ok("grid"), ok("bi"), ok("bi") + sum(r["bi"] != "1" and r["birect"] == "1" for r in x),
            ok("net"), ok("net") + sum(r["net"] != "1" and r["netrect"] == "1" for r in x), anyok,
            med("grid_us"), med("bi_us"), med("birect_us"), med("npu_us"), med("net_us")))
    out = ROOT / "results" / ("replay_%s.md" % model)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
