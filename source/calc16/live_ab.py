"""Live preview A/B with qr_mode = cycle: the side path runs grid ("qr side"),
EgoQR ("qr ego"), rect and par ("qr rect mode=...") on processed frames in turn.

Input is a hilog dump (capture_live.sh). A frame is read when the text is
RK3568-QR-01; over budget means side_us > 39980. Takes are runs of lines with
the code located, split where nothing is located for --gap seconds.

  python live_ab.py results/live/qr_live16.txt [--since 20:07:46] [--gap 8]
Writes results/live_ab.md.
"""
import argparse
import re
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
PAYLOAD = "RK3568-QR-01"
BUDGET = 39980
LINE = re.compile(r"^\d\d-\d\d (\d\d:\d\d:\d\d\.\d+).*?qr (side|ego|rect) (?:mode=(\w+) )?(\d+) x (\d+) (.*)$")
MODES = ("side", "ego", "rect", "par", "early")
NAME = {"side": "原来的旁路（格子，失败送网络）", "ego": "EgoQR 顺序加预算",
        "rect": "加拉正，seq", "par": "加拉正，CPU 和 NPU 并行",
        "early": "并行，网络输出先于拉正"}


def seconds(t):
    h, m, s = t.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def how(mode, kv):
    # qr ego logs ok=1 for any read; step tells direct from enhanced.
    if mode == "ego":
        return kv.get("step", "-")
    if kv.get("ok") == "1":
        return "direct"
    for k in ("grid", "birect", "bi", "netrect", "net"):
        if kv.get(k) == "1":
            return k
    return "-"


def parse(path, since):
    rows = []
    for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE.match(raw)
        if not m:
            continue
        t = seconds(m.group(1))
        if since is not None and t < since:
            continue
        kv = dict(p.split("=", 1) for p in m.group(6).split() if "=" in p)
        mode = m.group(3) if m.group(2) == "rect" else m.group(2)
        rows.append({"t": t, "mode": mode, "loc": kv.get("loc") == "1",
                     "read": kv.get("text", "") == PAYLOAD, "how": how(mode, kv),
                     "us": int(kv.get("side_us", "-1"))})
    return rows


def takes(rows, gap):
    out, cur, last = [], [], None
    for r in rows:
        if r["loc"]:
            if last is not None and r["t"] - last > gap and cur:
                out.append(cur)
                cur = []
            last = r["t"]
        if last is not None and r["t"] - last <= gap:
            cur.append(r)
    if cur:
        out.append(cur)
    return [tk for tk in out if sum(r["loc"] for r in tk) >= 10]


def pct(a, b):
    return "-" if b == 0 else "%d/%d (%.0f%%)" % (a, b, 100.0 * a / b)


def table(rows):
    lines = ["| 做法 | 帧 | 定位到 | 定位到时读出 | 定位到、直接失败时读出 | 中位 ms | p90 ms | 最长 ms | 超 40 ms | 读出靠哪步 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for mode in MODES:
        rs = [r for r in rows if r["mode"] == mode]
        if not rs:
            continue
        loc = [r for r in rs if r["loc"]]
        hard = [r for r in loc if r["how"] != "direct"]
        us = sorted(r["us"] for r in rs)
        steps = {}
        for r in rs:
            if r["read"]:
                steps[r["how"]] = steps.get(r["how"], 0) + 1
        lines.append("| %s | %d | %d | %s | %s | %.1f | %.1f | %.1f | %d | %s |" % (
            NAME[mode], len(rs), len(loc), pct(sum(r["read"] for r in loc), len(loc)),
            pct(sum(r["read"] for r in hard), len(hard)), statistics.median(us) / 1000.0,
            us[min(len(us) - 1, int(0.9 * len(us)))] / 1000.0, us[-1] / 1000.0,
            sum(u > BUDGET for u in us), " ".join("%s:%d" % kv for kv in sorted(steps.items()))))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--since", default=None)
    ap.add_argument("--gap", type=float, default=8.0)
    args = ap.parse_args()
    since = seconds(args.since) if args.since else None
    rows = parse(args.log, since)
    if not rows:
        print("no qr lines")
        return
    tks = takes(rows, args.gap)
    out = ["# 预览实拍 A/B（qr_mode = cycle）", "",
           "日志 `%s`，处理帧按 格子 / EgoQR / 拉正 / 并行 轮流。连续 %.0f 秒定位不到就切成下一段，"
           "定位到少于 10 帧的段不算。" % (Path(args.log).name, args.gap), "", "## 合计", ""]
    out += table([r for tk in tks for r in tk])
    for i, tk in enumerate(tks, 1):
        t0, t1 = tk[0]["t"], tk[-1]["t"]
        out += ["", "## 第 %d 段（%02d:%02d:%02d 起，%.0f 秒）" % (
            i, t0 // 3600, t0 % 3600 // 60, t0 % 60, t1 - t0), ""]
        out += table(tk)
    text = "\n".join(out) + "\n"
    (ROOT / "results" / "live_ab.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
