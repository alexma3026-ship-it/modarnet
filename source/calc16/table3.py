"""Table 3: the same network (ours, 3000 steps, 4000 crops) trained on each
data set, scored like table 1. Reads results/table1/<entry>.json written by
`table1.py ours@ours_<data>`; writes results/table3.md."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import table1  # noqa: E402

ROWS = (
    ("random（calc11 生成器）", "ours@ours_random"),
    ("uniform（转台均匀）", "ours@ours_uniform"),
    ("patent（专利式筛选）", "ours@ours_patent"),
    ("hard（解码器反馈）", "ours"),
    ("hard + OHEM", "ours@ours_hard_ohem"),
)


def main():
    stats = json.loads((ROOT / "results" / "data_stats.json").read_text(encoding="utf-8"))
    lines = ["# 表 3：训练数据消融", "",
             "同一网络 ours（cond，3000 步，batch 16），只换训练集，每份 4000 张。测试同表 1："
             "格子失败的实拍帧，合成难样本 541 张。002 只做测试。", "",
             "| 训练集 | 003 zxing / 微信 / 拉正 / 级联 | 002 zxing / 微信 / 拉正 / 级联 | "
             "calc10 | 002 软判决 | 合成 zxing / 拉正 / 级联 | 40-60 | 60-100 | 100+ |",
             "|" + " --- |" * 9]
    for name, entry in ROWS:
        path = table1.OUT / (entry + ".json")
        if not path.is_file():
            lines.append("| %s | 未跑 |" % name)
            continue
        cells = table1.summary_line(json.loads(path.read_text(encoding="utf-8"))).split("|")[2:]
        lines.append("| %s |%s" % (name, "|".join(cells)))
    lines += ["", "数据集本身（`data_stats.json`）：", "", "| 集 | 试了 | 接受率 | 框边长 p10/中位/p90 |",
              "| --- | --- | --- | --- |"]
    for k in ("random", "uniform", "patent", "hard"):
        s = stats.get(k, {})
        side = s.get("side", [None] * 3)
        side_txt = "无框" if not side or side[0] != side[0] else "%g / %g / %g" % tuple(side)
        lines.append("| %s | %s | %.1f%% | %s |" % (k, s.get("tried", "-"), 100 * s.get("accept", 0), side_txt))
    (ROOT / "results" / "table3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
