"""T35: other frame budgets measured from the existing live logs.

The side path never truncates a frame at 39.98 ms: every processed frame runs to
its first read and logs side_us. A read under budget B' is therefore simply
read and side_us <= B', for any B', from the same P3 logs. This gives measured
par-versus-early outcomes at 30, 25, 20 and 15 frames/s without new runs. The
CPU inflation kappa is not varied here; only B is.

For each P3 clip and B, the model is evaluated twice:
  in-sample : parameters from the same P3 clip;
  forecast  : parameters from the matching P2 clip only (no early runs seen).
Choices are called with the calc26 rule (|par - early| <= 2 points is a tie).

Caveat: at a different frame rate the camera would deliver frames on another
grid, so the set of frames the side path picks up would differ slightly; the
per-frame work does not change.

  python budget.py
Writes results/budget.md and results/budget.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc26"))
import criterion as C  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BUDGETS = (25.0, 33.3, 39.98, 50.0, 66.7)


def main():
    clips = list(C.CLIPS)
    data = {c[0]: C.load(c) for c in clips}
    C.O0, C.H, _, _ = C.calibrate_overhead([data[c[0]] for c in clips])
    params = {k: C.estimate(v) for k, v in data.items()}
    pools = {k: C.time_pool(v) for k, v in data.items()}
    times = {k: C.sample_times(v) for k, v in pools.items()}

    out = ["# T35 用现有 P3 日志实测其他帧预算下的 par 与 early（calc27）", "",
           "由 `budget.py` 生成。旁路不在 39.98 ms 截断，每帧都跑到首次读出并记录 `side_us`，所以任一预算 B 下的实测识别 = 读出且 `side_us` ≤ B。"
           "只改变 B，不改变 CPU 抢占。样本内参数取 P3 本段；事前预测参数只取对应 P2 段（P2 从未运行 early）。"
           "两种顺序相差不超过 2 个百分点记为持平。单位：识别率 %。", "",
           "| P3 段 | B (ms) | 实测 par | 实测 early | 实测较优 | 样本内 par / early | 样本内选择 | 事前 par / early | 事前选择 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    res, hit_in, hit_fc, n_dec, n_all = [], 0, 0, 0, 0
    for p3, p2 in C.P2_FOR_P3.items():
        rows = data[p3]
        for B in BUDGETS:
            kp, np_ = C.measured(rows, "par", B)
            ke, ne = C.measured(rows, "early", B)
            mp, me = kp / np_, ke / ne
            ip = C.expected_rate("par", params[p3], times[p3], B)
            ie = C.expected_rate("early", params[p3], times[p3], B)
            fp = C.expected_rate("par", params[p2], times[p2], B, forecast=True)
            fe = C.expected_rate("early", params[p2], times[p2], B, forecast=True)
            best, ci_, cf = C.pick(mp, me), C.pick(ip, ie), C.pick(fp, fe)
            n_all += 1
            hit_in += ci_ == best
            hit_fc += cf == best
            n_dec += best != "持平"
            out.append("| %s | %.2f | %d/%d (%.1f) | %d/%d (%.1f) | %s | %.1f / %.1f | %s | %.1f / %.1f | %s |" % (
                p3, B, kp, np_, 100 * mp, ke, ne, 100 * me, best, 100 * ip, 100 * ie, ci_, 100 * fp, 100 * fe, cf))
            res.append({"clip": p3, "B": B, "m_par": mp, "m_early": me, "in": [ip, ie], "fc": [fp, fe],
                        "best": best, "in_pick": ci_, "fc_pick": cf})
    out += ["", "共 %d 个（段 × 预算）格，实测分出高低的 %d 格。选择与实测较优（含持平）一致：样本内 %d/%d，事前预测 %d/%d。" % (
        n_all, n_dec, hit_in, n_all, hit_fc, n_all), ""]
    text = "\n".join(out) + "\n"
    (ROOT / "results" / "budget.md").write_text(text, encoding="utf-8")
    (ROOT / "results" / "budget.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
