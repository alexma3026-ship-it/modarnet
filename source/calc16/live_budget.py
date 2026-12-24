"""Live preview reads within the 39.98 ms budget, per kept clip.

Only log lines inside each clip's recording window count. A frame is read when
it was located, direct decode failed, the text equals that clip's payload and
side_us <= 39980. Measure lines are skipped.

  python live_budget.py
Writes results/live_budget.md.
"""
import statistics
import sys
from pathlib import Path

from live_ab import BUDGET, LINE, MODES, NAME, seconds

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
LIVE = ROOT / "results" / "live"
CLIPS = [
    ("10-18 011–013", "qr_live16.txt", "20:18:40", "20:21:10", "RK3568-QR-01"),
    ("020 开灯", "qr_live19.txt", "13:10:25", "13:11:31", "RK3568-QR-01"),
    ("022 关灯", "qr_live20.txt", "13:19:22", "13:20:24", "RK3568-QR-01"),
    ("027 糊图", "qr_live23.txt", "13:54:48", "13:56:05", "RK3568-QR-01"),
    ("029 远", "qr_live25.txt", "14:04:54", "14:06:14", "RK3568-QR-01"),
    ("033 纸、暗", "qr_live28.txt", "14:37:47", "14:38:51", "RK3568-QR-01"),
    ("039 换内容 v1", "qr_live34.txt", "14:58:32", "14:59:38", "T4-CONTENT-01"),
    ("040 版本 2", "qr_live35.txt", "15:02:02", "15:03:06", "T4-VERSION-02"),
    ("043 糊图", "qr_live37.txt", "15:52:11.580", "15:53:14.610", "RK3568-QR-01"),
    ("044 版本 2", "qr_live37.txt", "15:56:10.082", "15:57:16.503", "T4-VERSION-02"),
    ("045 纸、暗", "qr_live37.txt", "16:00:23.935", "16:01:43.117", "RK3568-QR-01"),
    ("046 开灯", "qr_live37.txt", "16:04:35.706", "16:06:03.650", "RK3568-QR-01"),
]


def rows_of(log, a, b, payload):
    t0, t1 = seconds(a), seconds(b)
    rows = []
    for raw in (LIVE / log).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE.match(raw)
        if not m or not t0 <= seconds(m.group(1)) <= t1:
            continue
        if m.group(2) == "rect" and m.group(3) == "measure":
            continue
        kv = dict(p.split("=", 1) for p in m.group(6).split() if "=" in p)
        # qr ego logs ok=1 for any read (direct or enhanced); its direct read is step=direct.
        direct = kv.get("step") == "direct" if m.group(2) == "ego" else kv.get("ok") == "1"
        rows.append({"mode": m.group(3) if m.group(2) == "rect" else m.group(2),
                     "loc": kv.get("loc") == "1", "direct": direct,
                     "read": kv.get("text", "") == payload, "us": int(kv.get("side_us", "-1"))})
    return rows


def main():
    out = ["# 预览实拍，按 40 ms 预算计", "",
           "每段只取录像起止时间内的日志。分母是定位到、直接失败的帧；读出要求原文等于这段的码，且 side_us 不超过 39980。",
           "「不限时」是不管耗时的读出数，`live_ab19.md` 到 `live_ab40.md` 里的读出数是这个口径。",
           "cycle 模式下四路轮流拿帧，同一段里各路看的不是同一批帧。", "",
           "| 段 | 做法 | 定位到 | 直接失败 | 40 ms 内读出 | 不限时读出 | 超时 | 定位帧耗时中位 ms | 最长 ms |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, log, a, b, payload in CLIPS:
        rows = rows_of(log, a, b, payload)
        for mode in MODES:
            loc = [r for r in rows if r["mode"] == mode and r["loc"]]
            if not loc:
                continue
            hard = [r for r in loc if not r["direct"]]
            ok = sum(r["read"] and r["us"] <= BUDGET for r in hard)
            us = sorted(r["us"] for r in loc) or [0]
            out.append("| %s | %s | %d | %d | %d (%.0f%%) | %d | %d | %.1f | %.1f |" % (
                name, NAME[mode], len(loc), len(hard), ok, 100.0 * ok / max(1, len(hard)),
                sum(r["read"] for r in hard), sum(r["us"] > BUDGET for r in hard),
                statistics.median(us) / 1000.0, us[-1] / 1000.0))
    text = "\n".join(out) + "\n"
    (ROOT / "results" / "live_budget.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
