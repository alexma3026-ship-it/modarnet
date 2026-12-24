"""EgoQR path in the live clips: which step read each located, direct-failed frame
within 39.98 ms, and where the unread ones stopped for lack of budget.

  python live_ego_steps.py
Writes results/live_ego_steps.md.
"""
import sys
from collections import Counter
from pathlib import Path

from live_ab import BUDGET, LINE, seconds
from live_budget import CLIPS, LIVE

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent


def ego_rows(log, a, b, payload):
    t0, t1 = seconds(a), seconds(b)
    rows = []
    for raw in (LIVE / log).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE.match(raw)
        if not m or m.group(2) != "ego" or not t0 <= seconds(m.group(1)) <= t1:
            continue
        kv = dict(p.split("=", 1) for p in m.group(6).split() if "=" in p)
        if kv.get("loc") != "1" or kv.get("step") == "direct":
            continue
        rows.append({"step": kv.get("step", "-"), "stop": kv.get("stop", "-"),
                     "read": kv.get("text", "") == payload, "us": int(kv.get("side_us", "-1"))})
    return rows


def main():
    out = ["# EgoQR 一路的预览实拍分步", "",
           "只看定位到、直接失败的帧（`step` 不是 `direct`）。读出要求原文对且 side_us 不超过 39980。",
           "「停在」是没读出时预算保护在哪一步前停下（`-` 为全部跑完仍未读出）。", "",
           "| 段 | 直接失败 | 40 ms 内读出 | 读出靠哪步 | 没读出时停在 |",
           "| --- | --- | --- | --- | --- |"]
    for name, log, a, b, payload in CLIPS:
        rows = ego_rows(log, a, b, payload)
        if not rows:
            continue
        ok = [r for r in rows if r["read"] and r["us"] <= BUDGET]
        steps = Counter(r["step"] for r in ok)
        stops = Counter(r["stop"] for r in rows if not r["read"])
        out.append("| %s | %d | %d | %s | %s |" % (
            name, len(rows), len(ok), " ".join("%s:%d" % kv for kv in steps.most_common()) or "-",
            " ".join("%s:%d" % kv for kv in stops.most_common()) or "-"))
    text = "\n".join(out) + "\n"
    (ROOT / "results" / "live_ego_steps.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
