"""Scheduling criterion for cascaded QR enhancement under a streaming frame budget.

Reads the same live-preview hilog windows as calc16/live_budget.py and
  1. estimates, per clip, step success rates q and per-frame step times (T30);
  2. predicts the in-budget reads of seq / par / early with the expected-read
     model R(pi; B) and compares them with the measured counts (T31), including
     a P2 -> P3 forecast of par versus early that uses only P2 logs;
  3. sweeps the frame budget B and the CPU inflation kappa (T32).

Model. After direct decode d, the cheap prefix (grid g, bilinear b) runs on the
CPU. The NPU request starts right after the crop and returns after n. Two heavy
steps remain: rectification R (CPU, c_R) and decoding the network output N
(CPU, c_N, can only start once the NPU has returned). The last step is
net-output rectification NR (c_NR). Completion times:
  par / early share the prefix a = d + g + b
  par   : T_R = a + c_R,                T_N = max(T_R, d + n) + c_N
  early : T_N = max(a, d + n) + c_N,    T_R = T_N + c_R
  seq   : T_R = a + c_R,                T_N = T_R + n + c_N    (NPU after R)
A frame counts when the first successful step ends no later than B.

Criterion (closed form). Once the prefix has failed, put first the heavy step
with the larger gain per unit of CPU time, rho_R = q_R / c_R versus
rho_N = q_N / (w + c_N) with w = max(0, d + n - a) the NPU wait; if both fit in
B the order does not change the reads. This is the Simon-Kadane ratio rule with
the NPU wait added and truncated at the frame deadline.

  python criterion.py
Writes results/criterion.md, results/criterion.json and results/sweep.csv.
"""
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc16"))
from live_ab import BUDGET, LINE, seconds  # noqa: E402
from live_budget import CLIPS, LIVE  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

B0 = BUDGET / 1000.0
MEASURE = ("041 测时", "qr_live36.txt", "15:08:12", "15:09:16", "RK3568-QR-01")
# P2 clip used to forecast each P3 clip (same scene, recorded on another day/run)
P2_FOR_P3 = {"043 糊图": "027 糊图", "044 版本 2": "040 版本 2",
             "045 纸、暗": "033 纸、暗", "046 开灯": "020 开灯"}
# replay medians (table 6-4) against live medians (live_ab36): rect 16.0 / 8.7
KAPPA_LIVE = 16.0 / 8.7
TIME_KEYS = ("direct_us", "grid_us", "bi_us", "birect_us", "npu_us", "net_us", "netrect_us")
SHORT = {"direct_us": "d", "grid_us": "g", "bi_us": "b", "birect_us": "cR",
         "npu_us": "n", "net_us": "cN", "netrect_us": "cNR"}
ORDERS = ("rect", "par", "early")
ORDER_NAME = {"rect": "顺序 seq", "par": "校正优先 par", "early": "网络优先 early"}
RNG = np.random.default_rng(0)
M = 40000


def load(clip, modes=ORDERS + ("measure",)):
    name, log, a, b, payload = clip
    t0, t1 = seconds(a), seconds(b)
    rows = []
    for raw in (LIVE / log).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE.match(raw)
        if not m or m.group(2) != "rect" or not t0 <= seconds(m.group(1)) <= t1:
            continue
        mode = m.group(3)
        if mode not in modes:
            continue
        kv = dict(p.split("=", 1) for p in m.group(6).split() if "=" in p)
        if kv.get("loc") != "1" or kv.get("ok") == "1":
            continue
        good = kv.get("text") == payload
        r = {"mode": mode, "read": good, "us": int(kv.get("side_us", "-1"))}
        for s in ("grid", "bi", "birect", "net", "netrect"):
            v = int(kv.get(s, "-1"))
            r[s] = -1 if v < 0 else int(v == 1 and good)
        for k in TIME_KEYS:
            v = int(kv.get(k, "-1"))
            r[SHORT[k]] = v / 1000.0 if v >= 0 else None
        rows.append(r)
    return rows


def rate(num, den):
    return (num / den) if den else 0.0


def estimate(rows):
    """Step success rates. Conditional rates are only taken where the step ran."""
    p = {}
    g = [r for r in rows if r["grid"] >= 0]
    p["qG"] = rate(sum(r["grid"] == 1 for r in g), len(g))
    b = [r for r in g if r["grid"] == 0 and r["bi"] >= 0]
    p["qB"] = rate(sum(r["bi"] == 1 for r in b), len(b))
    rest = [r for r in b if r["bi"] == 0]
    rf = [r for r in rest if r["mode"] in ("rect", "par")]          # R ran before N
    ef = [r for r in rest if r["mode"] == "early"]                  # N ran before R
    ms = [r for r in rest if r["mode"] == "measure"]               # everything ran
    p["nR"], p["nE"] = len(rf), len(ef)
    p["qR"] = rate(sum(r["birect"] == 1 for r in rf), len(rf))
    nr = [r for r in rf if r["birect"] == 0 and r["net"] >= 0]
    p["qN_notR"] = rate(sum(r["net"] == 1 for r in nr), len(nr))
    p["qN"] = rate(sum(r["net"] == 1 for r in ef), len(ef)) if ef else None
    rn = [r for r in ef if r["net"] == 0 and r["birect"] >= 0]
    p["qR_notN"] = rate(sum(r["birect"] == 1 for r in rn), len(rn)) if ef else None
    last = [r for r in rest if r["netrect"] >= 0]
    p["qNR"] = rate(sum(r["netrect"] == 1 for r in last), len(last))
    if ms:
        both = [(r["birect"] == 1, r["net"] == 1) for r in ms]
        p["measure"] = {"n": len(ms), "R": sum(x for x, _ in both), "N": sum(y for _, y in both),
                        "RN": sum(x and y for x, y in both)}
    return p


def time_pool(rows):
    """Per-frame step times (frames keep their own times so CPU stalls stay joint);
    a step that did not run on a frame is filled with a draw from the clip."""
    keys = list(SHORT.values())
    mat = np.array([[np.nan if r[k] is None else r[k] for k in keys] for r in rows] or [[0.0] * len(keys)])
    for j in range(len(keys)):
        col = mat[:, j]
        have = col[~np.isnan(col)]
        miss = np.isnan(col)
        col[miss] = RNG.choice(have, miss.sum()) if have.size else 0.0
    return {k: mat[:, j] for j, k in enumerate(keys)}


def calibrate_overhead(clips_rows):
    """Fixed CPU overheads outside the step timers, from seq-mode frames only:
    o0 after every read (luma, logging), h between grid and bilinear (crop, resize)."""
    rg, rb = [], []
    for rows in clips_rows:
        for r in rows:
            if r["mode"] != "rect":
                continue
            if r["grid"] == 1:
                rg.append(r["us"] / 1000.0 - (r["d"] + r["g"]))
            elif r["bi"] == 1:
                rb.append(r["us"] / 1000.0 - (r["d"] + r["g"] + r["b"]))
    o0 = float(np.median(rg))
    return o0, float(np.median(rb)) - o0, len(rg), len(rb)


O0, H = 0.0, 0.0


def sample_times(pool, cpu_scale=1.0):
    idx = RNG.integers(0, len(pool["d"]), M)
    t = {k: v[idx] for k, v in pool.items()}
    for k in ("d", "g", "b", "cR", "cN", "cNR"):
        t[k] = t[k] * cpu_scale
    t["o0"] = np.full(M, O0 * cpu_scale)
    t["h"] = np.full(M, H * cpu_scale)
    return t


def completion(order, t):
    """Completion time of a read at each step. In par / early the frame also joins
    the NPU thread before returning, so a CPU read ends no earlier than the NPU."""
    a_g = t["d"] + t["g"] + t["o0"]
    a = a_g + t["h"] + t["b"]
    npu = t["d"] + t["n"] + t["o0"]
    if order == "par":
        tR = a + t["cR"]
        tN = np.maximum(tR, npu) + t["cN"]
        tNR = tN + t["cNR"]
        a_g, a, tR = np.maximum(a_g, npu), np.maximum(a, npu), np.maximum(tR, npu)
    elif order == "early":
        tN = np.maximum(a, npu) + t["cN"]
        tR = tN + t["cR"]
        tNR = tR + t["cNR"]
        a_g, a = np.maximum(a_g, npu), np.maximum(a, npu)
    else:
        tR = a + t["cR"]
        tN = tR + t["n"] + t["cN"]
        tNR = tN + t["cNR"]
    return a_g, a, tR, tN, tNR


def heavy_probs(order, p, forecast=False):
    """P(first heavy step reads), P(only the second reads), P(NR reads | both fail)."""
    qR, qNnR = p["qR"], p["qN_notR"]
    if order in ("rect", "par"):
        first, second = qR, (1 - qR) * qNnR
    else:
        if p["qN"] is not None and not forecast:
            qN, qRnN = p["qN"], p["qR_notN"]
        else:                                   # independence of R and N
            qN, qRnN = qNnR, qR
        first, second = qN, (1 - qN) * qRnN
    return first, second, p["qNR"]


def expected_rate(order, p, t, B, forecast=False):
    a_g, a, tR, tN, tNR = completion(order, t)
    first, second, qNR = heavy_probs(order, p, forecast)
    t1, t2 = (tR, tN) if order in ("rect", "par") else (tN, tR)
    heavy = first * (t1 <= B) + second * (t2 <= B) + (1 - first - second) * qNR * (tNR <= B)
    val = p["qG"] * (a_g <= B) + (1 - p["qG"]) * (p["qB"] * (a <= B) + (1 - p["qB"]) * heavy)
    return float(np.mean(val))


def measured(rows, order, B=B0):
    sel = [r for r in rows if r["mode"] == order]
    return sum(r["read"] and r["us"] / 1000.0 <= B for r in sel), len(sel)


def delta(p, t, B, forecast=False):
    """Two heavy steps after the prefix failed. With F_X = P(X alone ends by B) and
    F_XY = P(X then Y ends by B), R first beats N first iff
      Delta = qR F_R - qN F_N + qN(1-qR) F_RN - qR(1-qN) F_NR > 0.
    Under independence this is qR F_R - qN F_N + (qN - qR) F_both."""
    _, _, tR_p, tN_p, _ = completion("par", t)
    _, a_e, _, _, _ = completion("early", t)
    _, _, tR_e, tN_e, _ = completion("early", t)
    F_R, F_RN = float(np.mean(tR_p <= B)), float(np.mean(tN_p <= B))
    F_N, F_NR = float(np.mean(tN_e <= B)), float(np.mean(tR_e <= B))
    qR = p["qR"]
    if p["qN"] is not None and not forecast:
        qN, qRnN = p["qN"], p["qR_notN"]
    else:
        qN, qRnN = p["qN_notR"], qR
    d = qR * F_R + (1 - qR) * p["qN_notR"] * F_RN - (qN * F_N + (1 - qN) * qRnN * F_NR)
    regime = "两步都放得下" if min(F_RN, F_NR) >= 0.9 else ("只放得下一步" if max(F_RN, F_NR) <= 0.1 else "部分帧放得下两步")
    return {"qR": qR, "qN": qN, "F_R": F_R, "F_N": F_N, "F_RN": F_RN, "F_NR": F_NR,
            "delta": d, "regime": regime}


TIE = 0.02


def pick(v_par, v_early):
    if abs(v_par - v_early) <= TIE:
        return "持平"
    return "par" if v_par > v_early else "early"


def main():
    clips = list(CLIPS) + [MEASURE]
    data, params, pools = {}, {}, {}
    for c in clips:
        rows = load(c)
        data[c[0]] = rows
        params[c[0]] = estimate(rows)
        pools[c[0]] = time_pool(rows)
    global O0, H
    O0, H, n_g, n_b = calibrate_overhead([data[c[0]] for c in CLIPS])

    out = ["# 流式预算下级联调度判据：参数估计、预测对实测与扫描（calc26）", "",
           "由 `criterion.py` 生成。日志窗口与 `calc16/live_budget.py` 相同，另加 P2 测时段（`qr_live36.txt`，measure 模式每步都跑）。",
           "分母是定位到、直接失败的帧；读出要求原文匹配。q 只在该步实际运行的帧上估计。时间单位 ms。",
           "各帧的步骤耗时按帧成组抽样（同一帧的 CPU 抢占一起保留），该帧没跑到的步骤从同段其他帧补。", "",
           "步骤计时之外的固定开销只用顺序调度（seq）的帧标定：放大二值化读出的帧 side_us 比 d+g 多 o0 = %.2f ms（%d 帧中位），"
           "双线性读出的帧比 d+g+b 多 o0+h，得 h = %.2f ms（%d 帧中位，裁块与缩放）。并行调度下读出后还要等 NPU 线程汇合，"
           "所以 CPU 步骤的完成时刻不早于 NPU 返回。" % (O0, n_g, H, n_b), ""]

    # T30 parameters
    out += ["## T30 参数估计", "",
            "| 段 | 帧数（R 先 / N 先） | qG | qB | qR | qN∣¬R | qN | qR∣¬N | qNR | d | g | b | cR | n | cN |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in clips:
        p, pool = params[c[0]], pools[c[0]]
        med = {k: float(np.median(v)) for k, v in pool.items()}
        fmt = lambda x: "—" if x is None else "%.2f" % x  # noqa: E731
        out.append("| %s | %d / %d | %s | %s | %s | %s | %s | %s | %s | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |" % (
            c[0], p["nR"], p["nE"], fmt(p["qG"]), fmt(p["qB"]), fmt(p["qR"]), fmt(p["qN_notR"]),
            fmt(p["qN"]), fmt(p["qR_notN"]), fmt(p["qNR"]),
            med["d"], med["g"], med["b"], med["cR"], med["n"], med["cN"]))
    ms = params[MEASURE[0]].get("measure")
    if ms:
        n, R, N, RN = ms["n"], ms["R"], ms["N"], ms["RN"]
        out += ["", "P2 测时段（每步都跑，%d 帧前缀失败）：校正读出 %d、网络直接读出 %d、两者都读出 %d。"
                "该段几乎全由校正读出，¬R 的帧太少，不能用来检验 R、N 独立的近似。" % (n, R, N, RN)]

    # T31 in-sample prediction
    out += ["", "## T31 预测对实测（39.98 ms，同段参数）", "",
            "预测 = 该段该顺序的帧数 × 模型期望识别率；顺序与参数都取自本段日志，检验的是时间模型本身。", "",
            "| 段 | 顺序 | 实测 | 预测 | 差 |", "| --- | --- | --- | --- | --- |"]
    pairs = []
    for c in CLIPS:
        rows, p, pool = data[c[0]], params[c[0]], pools[c[0]]
        t = sample_times(pool)
        for o in ORDERS:
            k, n = measured(rows, o)
            if not n:
                continue
            pred = n * expected_rate(o, p, t, B0)
            pairs.append((k, pred))
            out.append("| %s | %s | %d/%d | %.1f | %+.1f |" % (c[0], ORDER_NAME[o], k, n, pred, pred - k))
    err = [abs(pr - k) for k, pr in pairs]
    out += ["", "共 %d 组，平均绝对差 %.1f 帧，中位 %.1f 帧；实测与预测的皮尔逊相关 %.3f。" % (
        len(pairs), statistics.mean(err), statistics.median(err),
        float(np.corrcoef([k for k, _ in pairs], [pr for _, pr in pairs])[0, 1]))]

    # two-step deadline criterion per clip
    out += ["", "## 判据：两个重步骤谁先（39.98 ms，各段参数）", "",
            "F_R、F_N 为该步排第一时在截止前完成的帧比例，F_RN、F_NR 为两步都在截止前完成的比例。"
            "Delta > 0 选校正优先（par），< 0 选网络优先（early）。qN 没有实测（该段没跑过 early）时按 R、N 独立近似。", "",
            "| 段 | qR | qN | F_R | F_N | F_RN | F_NR | 区间 | Delta | 判据选择 | 实测 par | 实测 early |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    crit = {}
    for c in CLIPS:
        rows, p, pool = data[c[0]], params[c[0]], pools[c[0]]
        r = delta(p, sample_times(pool), B0, forecast=p["qN"] is None)
        crit[c[0]] = r
        kp, np_ = measured(rows, "par")
        ke, ne = measured(rows, "early")
        choice = "持平" if abs(r["delta"]) <= TIE else ("par" if r["delta"] > 0 else "early")
        out.append("| %s | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %s | %+.3f | %s | %s | %s |" % (
            c[0], r["qR"], r["qN"], r["F_R"], r["F_N"], r["F_RN"], r["F_NR"], r["regime"], r["delta"], choice,
            "%d/%d" % (kp, np_) if np_ else "—", "%d/%d" % (ke, ne) if ne else "—"))

    # P2 -> P3 forecast
    out += ["", "## T31 事前预测：只用 P2 日志预测 P3 的 par 与 early", "",
            "P2 各段只跑过 seq 和 par，没有跑过 early；q 与耗时全部取自对应的 P2 段，qN 按 R、N 条件独立近似为 qN∣¬R。",
            "预测率与实测率都是 39.98 ms 内识别 / 定位到且直接失败的帧；两种顺序相差不超过 %d 个百分点记为持平。"
            "遗憾 = 实测较优顺序的识别率 − 判据所选顺序的实测识别率（判据为持平时按两者较低者计）。" % round(100 * TIE), "",
            "| P3 段 | 参数来源 | 预测 par | 预测 early | 判据选择 | 实测 par | 实测 early | 实测较优 | 遗憾（百分点） |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    forecasts = {}
    for p3, p2 in P2_FOR_P3.items():
        p, pool = params[p2], pools[p2]
        t = sample_times(pool)
        fp = expected_rate("par", p, t, B0, forecast=True)
        fe = expected_rate("early", p, t, B0, forecast=True)
        kp, np_ = measured(data[p3], "par")
        ke, ne = measured(data[p3], "early")
        mp, me = rate(kp, np_), rate(ke, ne)
        choice, best = pick(fp, fe), pick(mp, me)
        got = {"par": mp, "early": me, "持平": min(mp, me)}[choice]
        regret = max(mp, me) - got
        forecasts[p3] = {"src": p2, "par": fp, "early": fe, "m_par": mp, "m_early": me,
                         "choice": choice, "best": best, "regret": regret}
        out.append("| %s | %s | %.1f%% | %.1f%% | %s | %d/%d (%.1f%%) | %d/%d (%.1f%%) | %s | %.1f |" % (
            p3, p2, 100 * fp, 100 * fe, choice, kp, np_, 100 * mp, ke, ne, 100 * me, best, 100 * regret))

    # T32 sweep
    budgets = (33.3, 39.98, 50.0, 66.7)
    kappas = (1.0, 1.8, 3.0, 4.3)
    sweep_rows = []
    show = ("039 换内容 v1", "043 糊图", "044 版本 2", "046 开灯")
    out += ["", "## T32 帧预算与耗时膨胀扫描", "",
            "把各段实时预览的 CPU 步骤耗时除以 %.2f（第 6.4.1 节回放与实时预览的单应校正中位比 16.0/8.7）还原为回放口径，再乘以 kappa；NPU 往返不缩放（NPU 不受相机线程抢占）。"
            "参数取各段自己的日志；early 的 qN 有实测时用实测，否则按独立近似。表中为三种顺序的期望识别率（%%），箭头后为 par 与 early 中较优者，"
            "两者相差不超过 %d 个百分点记为持平（seq 仅在三者都很低时偶尔最高）。kappa = 1 对应存图回放，kappa ≈ 1.8 对应本文实时预览。" % (KAPPA_LIVE, round(100 * TIE)), ""]
    for name in show:
        p, pool = params[name], pools[name]
        out += ["### " + name, "", "| kappa \\ B | " + " | ".join("%.2f ms" % B for B in budgets) + " |",
                "| --- | " + " | ".join("---" for _ in budgets) + " |"]
        for kp_ in kappas:
            t = sample_times(pool, cpu_scale=kp_ / KAPPA_LIVE)
            cells = []
            for B in budgets:
                v = {o: expected_rate(o, p, t, B, forecast=p["qN"] is None) for o in ORDERS}
                lab = pick(v["par"], v["early"])
                cells.append("seq %.0f / par %.0f / early %.0f → %s" % (
                    100 * v["rect"], 100 * v["par"], 100 * v["early"], lab))
                sweep_rows.append({"clip": name, "kappa": kp_, "B": B, **{o: v[o] for o in ORDERS}, "win": lab})
            out.append("| %.1f | %s |" % (kp_, " | ".join(cells)))
        out.append("")

    text = "\n".join(out) + "\n"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "criterion.md").write_text(text, encoding="utf-8")
    (ROOT / "results" / "criterion.json").write_text(json.dumps(
        {"params": params, "forecast": forecasts, "sweep": sweep_rows}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    with open(ROOT / "results" / "sweep.csv", "w", encoding="utf-8") as f:
        f.write("clip,kappa,B,seq,par,early,win\n")
        for r in sweep_rows:
            f.write("%s,%.1f,%.2f,%.4f,%.4f,%.4f,%s\n" % (r["clip"], r["kappa"], r["B"], r["rect"], r["par"], r["early"], r["win"]))
    print(text)


if __name__ == "__main__":
    main()
