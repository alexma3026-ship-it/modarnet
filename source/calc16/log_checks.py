"""Answer the log-only TODOs from the existing preview log and board replay CSV.

T2  over-40ms frames in the 20:18 cycle take
T12 why EgoQR direct-reads 40/47
T13 whether rect/par logs a grid read
T14 the two v002 frames nobody reads
T15 par wait after the CPU path already decoded
T16 what birect_us includes
T8  NPU time alone (measure) against NPU time while the CPU path runs (par)
"""
import csv
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LINE = re.compile(r"^\d\d-\d\d (\d\d:\d\d:\d\d\.\d+).*?qr (side|ego|rect) (?:mode=(\w+) )?(.*)$")
BUDGET = 39980
SINCE = 20 * 3600 + 18 * 60 + 40


def seconds(text):
    h, m, s = text.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def live_rows():
    rows = []
    for raw in (ROOT / "results" / "live" / "qr_live16.txt").read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE.match(raw)
        if not m or seconds(m.group(1)) < SINCE:
            continue
        kv = dict(p.split("=", 1) for p in m.group(4).split() if "=" in p)
        mode = m.group(3) if m.group(2) == "rect" else m.group(2)
        kv["mode"] = mode
        kv["t"] = seconds(m.group(1))
        rows.append(kv)
    return rows


def num(row, key):
    try:
        return int(row.get(key, "-1"))
    except ValueError:
        return -1


def med(vals):
    vals = [v for v in vals if v >= 0]
    return st.median(vals) / 1000 if vals else float("nan")


def main():
    rows = live_rows()
    lines = ["# 日志核对", "",
             "预览日志是 `calc16/results/live/qr_live16.txt`，从 20:18:40 起，和 `live_ab.md` 同一段。",
             "回放是 `replay_ours_l1_nocond_gain.csv`，存图在板上跑，不是这次预览。", ""]

    lines += ["## T2 超过 40 毫秒的帧", "",
              "seq 是 `mode=rect`，并行是 `mode=par`。时间是日志里各段微秒。", ""]
    lines.append("| 时刻 | 模式 | 总 ms | 直接 | 格子 | 双线性 | 拉正 | NPU | 网络 zxing | 网络拉正 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        if r["mode"] not in ("rect", "par") or num(r, "side_us") <= BUDGET:
            continue
        lines.append("| %s | %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |" % (
            r["t"], r["mode"], num(r, "side_us") / 1000, num(r, "direct_us") / 1000,
            num(r, "grid_us") / 1000, num(r, "bi_us") / 1000, num(r, "birect_us") / 1000,
            num(r, "npu_us") / 1000, num(r, "net_us") / 1000, num(r, "netrect_us") / 1000))
    lines += ["",
              "超时帧的 NPU 都在 10 毫秒左右，不是套接字把整帧拖住。",
              "拉正后的 zxing（netrect）或格子本身占了大头，同一秒里 seq 和 par 都慢，像是相机线程把这一拍的 CPU 抢走了。", ""]

    lines += ["## T12 EgoQR 一路直接读出（原记 40/47 是把 ego 的 ok=1 当成直接读出）", ""]
    for mode in ("side", "ego", "rect", "par"):
        loc = [r for r in rows if r["mode"] == mode and r.get("loc") == "1"]
        # qr ego logs ok=1 for any read; its direct read is step=direct.
        direct = [r for r in loc if (r.get("step") == "direct" if mode == "ego" else r.get("ok") == "1")]
        sides = [num(r, "side") for r in loc if num(r, "side") > 0]
        dside = [num(r, "side") for r in direct if num(r, "side") > 0]
        lines.append("- %s：定位 %d，直接读出 %d，定位框边长中位 %.0f，直接读出的框边长中位 %s" % (
            mode, len(loc), len(direct), st.median(sides) if sides else -1,
            "%.0f" % st.median(dside) if dside else "-"))
    lines += ["",
              "side 和 ego 的日志没有框边长，比不了远近。能比的是同一段画面、同一个直接解码函数：",
              "ego 定位到的 47 帧里 3 帧直接读出，rect 定位到的 45 帧里 1 帧直接读出，四路相近。",
              "ego 日志的 ok 表示整条支路读出（含增强步骤），直接读出要看 step=direct。",
              "以前按 ok=1 算成 40/47，把增强读出的 37 帧当成了直接读出。", ""]

    lines += ["## T13 拉正两路为什么没有格子读出", ""]
    for mode in ("rect", "par"):
        loc = [r for r in rows if r["mode"] == mode and r.get("loc") == "1" and r.get("ok") != "1"]
        g1 = sum(r.get("grid") == "1" for r in loc)
        g0 = sum(r.get("grid") == "0" for r in loc)
        lines.append("- %s：直接失败且定位到 %d 帧，grid=1 有 %d，grid=0 有 %d" % (mode, len(loc), g1, g0))
    lines += ["",
              "`live_ab.py` 的归类先看 grid 再看 bi。这两路的 grid 字段是 0 不是缺字段，格子跑了但没有读出，所以表里没有 grid。", ""]

    lines += ["## T14 002 上仍读不出的帧", ""]
    replay = list(csv.DictReader(open(ROOT / "results" / "replay_ours_l1_nocond_gain.csv", encoding="utf-8-sig")))
    missed = [r for r in replay if r["set"] == "v002" and r["mode"] == "measure" and r["rep"] == "1"
              and r["loc"] == "1" and r["ok"] == "0"
              and all(r[k] != "1" for k in ("grid", "bi", "birect", "net", "netrect"))]
    lines.append("| 文件 | 框边长 | 格子 | 双线性 | 拉正 | 网络 | 网络拉正 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for r in missed:
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            Path(r["file"]).name, r["side"], r["grid"], r["bi"], r["birect"], r["net"], r["netrect"]))
    lines += ["", "这两帧五步都是 0。框边长在 100 以上，不是远处小码。信息在裁块里不够，或者拉正没对上，单凭结局分不开，裁块图不在这份 csv 里。", ""]

    lines += ["## T15 并行时 CPU 已读出还要等多久", ""]
    par = [r for r in replay if r["mode"] == "par" and r["rep"] == "1" and r["loc"] == "1" and r["ok"] == "0"
           and r["text"] == "RK3568-QR-01" and int(r["first_us"]) >= 0]
    waits = [(int(r["side_us"]) - int(r["first_us"])) / 1000 for r in par]
    cpu_first = [r for r in par if r["netrect"] != "1" and r["net"] != "1"]
    waits_cpu = [(int(r["side_us"]) - int(r["first_us"])) / 1000 for r in cpu_first]
    lines.append("- par 第 1 次、读出的帧 %d，side 减 first 的中位 %.1f ms（这是读出之后到函数结束，含等 NPU 线程）。" % (
        len(par), st.median(waits) if waits else -1))
    lines.append("- 其中不是网络读出的 %d 帧，等待中位 %.1f ms。" % (
        len(cpu_first), st.median(waits_cpu) if waits_cpu else -1))
    lines += ["",
              "NPU 大约 8 毫秒就返回，CPU 的格子加双线性更慢，所以 join 的时候线程多半已经结束。",
              "等多余的中位只有 0.2 毫秒，对得上回放里 par 比 seq 高出来的零点几毫秒。", ""]

    lines += ["## T16 拉正 8.7 ms 包不包括解码", ""]
    lines += ["`replay.cpp` 的 `ReadWithRect` 把第一遍 `Scan` 记在 bi_us / net_us，把 `qr_rectify` 加上拉正图上的 `Scan` 记在 birect_us / netrect_us。",
              "measure 表里的「拉正 ms」是 birect_us 的中位，含拉正之后的那一次 zxing，不含双线性图自己的那一次。",
              "板上单独量的找方块加单应 7.3 到 7.8 ms，拉正后 zxing 0.9 ms，加起来就是这 8.7 ms。", ""]

    lines += ["## T8 CPU 和 NPU 同时跑时 NPU 慢多少", ""]
    for s in ("v003", "v002"):
        alone = [int(r["npu_us"]) for r in replay if r["set"] == s and r["mode"] == "measure" and r["rep"] == "1"
                 and int(r["npu_us"]) >= 0]
        both = [int(r["npu_us"]) for r in replay if r["set"] == s and r["mode"] == "par" and r["rep"] == "1"
                and int(r["npu_us"]) >= 0]
        lines.append("- %s：measure 里 NPU 单独中位 %.1f ms（%d 帧），par 里和 CPU 同时中位 %.1f ms（%d 帧）。" % (
            s, st.median(alone) / 1000, len(alone), st.median(both) / 1000, len(both)))
    lines += ["", "par 的 NPU 时间是 `rknn_run` 自己的计时，和 CPU 同时跑。中位没有变长，这次回放里看不出共享内存把 NPU 拖慢。", ""]

    text = "\n".join(lines) + "\n"
    out = ROOT / "results" / "log_checks.md"
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
