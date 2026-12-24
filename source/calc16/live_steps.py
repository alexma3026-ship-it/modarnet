"""Which step read each located direct-fail frame, all and within 39.98 ms.

Same clips and windows as live_budget.py. A read is credited to the first
step whose field is 1, in the order grid, bi, net, birect, netrect.

  python live_steps.py
Writes results/live_steps.md.
"""
import sys
from pathlib import Path

from live_ab import BUDGET, LINE, NAME, seconds
from live_budget import CLIPS, LIVE

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
STEPS = ("grid", "bi", "net", "birect", "netrect")
STEP_NAME = {"grid": "格子", "bi": "双线性", "net": "网络", "birect": "双线性加拉正", "netrect": "网络加拉正"}
MODES = ("side", "rect", "par", "early")


def main():
    out = ["# 预览实拍，各步读出（不限时 / 40 ms 内）", "",
           "分母是定位到、直接失败的帧。每帧记在第一个读出的步骤上，按格子、双线性、网络、双线性加拉正、网络加拉正的顺序查字段。",
           "这只是归类顺序，不是运行顺序：par 先跑双线性加拉正再解网络输出，early 先解网络输出再拉正。", "",
           "| 段 | 做法 | 直接失败 | " + " | ".join(STEP_NAME[s] for s in STEPS) + " |",
           "| --- | --- | --- | " + " | ".join("---" for _ in STEPS) + " |"]
    for name, log, a, b, payload in CLIPS:
        t0, t1 = seconds(a), seconds(b)
        lines = (LIVE / log).read_text(encoding="utf-8", errors="ignore").splitlines()
        for mode in MODES:
            n = 0
            by = {s: [0, 0] for s in STEPS}
            for raw in lines:
                m = LINE.match(raw)
                if not m or not t0 <= seconds(m.group(1)) <= t1:
                    continue
                md = m.group(3) if m.group(2) == "rect" else m.group(2)
                if md != mode:
                    continue
                kv = dict(p.split("=", 1) for p in m.group(6).split() if "=" in p)
                if kv.get("loc") != "1" or kv.get("ok") == "1":
                    continue
                n += 1
                if kv.get("text") != payload:
                    continue
                for s in STEPS:
                    if kv.get(s) == "1":
                        by[s][0] += 1
                        by[s][1] += int(kv.get("side_us", "-1")) <= BUDGET
                        break
            if n:
                out.append("| %s | %s | %d | " % (name, NAME[mode], n)
                           + " | ".join("%d / %d" % tuple(by[s]) for s in STEPS) + " |")
    text = "\n".join(out) + "\n"
    (ROOT / "results" / "live_steps.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
