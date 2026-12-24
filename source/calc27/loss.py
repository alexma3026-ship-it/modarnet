"""T36: label hits and read loss of the criterion against fixed orders.

Reads results/budget.json (T35). For each P3 clip and budget B the loss of a
policy is L = max(r_par, r_early) - r_chosen, with r the measured in-budget
read rates, in percentage points. A forecast "tie" is not a runnable order, so
it is scored twice: as the lower of the two (conservative bound, as in calc26)
and as a deployable rule that falls back to early on a tie. All cells weigh the
same. Hits compare a three-way label with the measured label under the calc26
rule (|par - early| <= 2 points is a tie), so a fixed order only hits cells
where it is strictly better. The forecast row with the tie kept is scored on its
raw label; the fallback row is scored on the order it actually runs.

  python loss.py
Writes results/loss.md.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GROUPS = (("39.98 ms（表 6-7）", lambda B: abs(B - 39.98) < 0.01),
          ("其他四档（表 6-8）", lambda B: abs(B - 39.98) >= 0.01),
          ("25、33.3 ms", lambda B: B < 39.0),
          ("50、66.7 ms", lambda B: B > 41.0),
          ("全部五档", lambda B: True))


def policies(c):
    mp, me = c["m_par"], c["m_early"]
    fc, ins = c["fc_pick"], c["in_pick"]
    get = {"par": mp, "early": me}
    return {
        "事前判据（原标签；持平按较低者）": (fc, {"持平": min(mp, me)}.get(fc, get.get(fc))),
        "事前判据（持平回退 early；按执行顺序）": ("early" if fc == "持平" else fc, get["early" if fc == "持平" else fc]),
        "样本内判据（持平按较低者）": (ins, {"持平": min(mp, me)}.get(ins, get.get(ins))),
        "固定 early": ("early", me),
        "固定 par": ("par", mp),
    }


def main():
    cells = json.loads((ROOT / "results" / "budget.json").read_text(encoding="utf-8"))
    names = list(policies(cells[0]))
    out = ["# T36 判据与固定顺序的标签命中与少读损失（calc27）", "",
           "由 `loss.py` 读 `results/budget.json`（T35）生成。每格损失 L = max(实测 par, 实测 early) − 所选顺序实测识别率，单位百分点；"
           "各格等权平均。事前判据判“持平”不是可运行的顺序，分两种记：按两路较低者（保守上界，同 calc26）与持平时默认 early。"
           "命中沿用 2 个百分点记持平、三分类精确一致的口径，固定顺序只在该顺序严格较优的格命中。"
           "“原标签”行按判据给出的三分类标签计命中（持平即标签“持平”）；“回退”行按持平回退后实际执行的顺序计命中与损失。"
           "5.2 一类的保守值是对持平逐格取较差一路的上界，不是某个可执行规则实际承受的损失。", "",
           "| 策略 | " + " | ".join("%s 命中 / 平均损失 / 最大损失" % g for g, _ in GROUPS) + " |",
           "| --- | " + " | ".join("---" for _ in GROUPS) + " |"]
    for name in names:
        row = []
        for _, keep in GROUPS:
            sel = [c for c in cells if keep(c["B"])]
            hit, loss = 0, []
            for c in sel:
                label, r = policies(c)[name]
                hit += label == c["best"]
                loss.append(100 * (max(c["m_par"], c["m_early"]) - r))
            row.append("%d/%d / %.1f / %.1f" % (hit, len(sel), sum(loss) / len(loss), max(loss)))
        out.append("| %s | %s |" % (name, " | ".join(row)))
    out += ["", "## 逐格", "", "| P3 段 | B (ms) | 实测 par | 实测 early | 实测较优 | 事前选择 | 事前损失（较低者） | 固定 early 损失 | 固定 par 损失 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in cells:
        pol = policies(c)
        best = max(c["m_par"], c["m_early"])
        out.append("| %s | %.2f | %.1f | %.1f | %s | %s | %.1f | %.1f | %.1f |" % (
            c["clip"], c["B"], 100 * c["m_par"], 100 * c["m_early"], c["best"], c["fc_pick"],
            100 * (best - pol[names[0]][1]), 100 * (best - c["m_early"]), 100 * (best - c["m_par"])))
    text = "\n".join(out) + "\n"
    (ROOT / "results" / "loss.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
