"""T34: rate-based reproduction error and bootstrap intervals for the calc26 criterion.

calc26 reports the 24-group reproduction as a correlation of read counts, whose
denominators range from 13 to 171 frames, which inflates r. Here the same model
is compared on read rates, and the frames of each clip are resampled to give
intervals for Delta (per clip), for the P2 -> P3 forecast gap (par - early),
and for the measured P3 gap. A choice is only called when its interval excludes 0.

  python robust26.py
Writes results/robust26.md and results/robust26.json.
"""
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc26"))
import criterion as C  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
NBOOT = 300
M_BOOT = 4000
RNG = np.random.default_rng(1)


def resample(rows):
    idx = RNG.integers(0, len(rows), len(rows))
    return [rows[i] for i in idx]


def ci(xs):
    return float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))


def call(lo, hi, pos, neg):
    if lo > 0:
        return pos
    if hi < 0:
        return neg
    return "不可分"


def main():
    clips = list(C.CLIPS) + [C.MEASURE]
    data = {c[0]: C.load(c) for c in clips}
    C.O0, C.H, _, _ = C.calibrate_overhead([data[c[0]] for c in C.CLIPS])
    params = {k: C.estimate(v) for k, v in data.items()}
    pools = {k: C.time_pool(v) for k, v in data.items()}

    out = ["# T34 calc26 判据的识别率口径误差与 bootstrap 区间（calc27）", "",
           "由 `robust26.py` 生成，模型与参数估计直接调用 `calc26/criterion.py`。区间为段内按帧有放回重抽 %d 次的 2.5～97.5 分位；"
           "每次重抽都重新估计 q 与耗时池，期望值用 %d 次耗时抽样。区间不含 0 才判为某一顺序较优，否则记“不可分”。" % (NBOOT, M_BOOT), ""]

    # 1. reproduction on rates
    pairs = []
    for c in C.CLIPS:
        rows, p, pool = data[c[0]], params[c[0]], pools[c[0]]
        t = C.sample_times(pool)
        for o in C.ORDERS:
            k, n = C.measured(rows, o)
            if n:
                pairs.append((c[0], o, k, n, C.expected_rate(o, p, t, C.B0)))
    mr = np.array([k / n for _, _, k, n, _ in pairs])
    pr = np.array([e for *_, e in pairs])
    cnt_r = float(np.corrcoef([k for _, _, k, _, _ in pairs], [n * e for _, _, _, n, e in pairs])[0, 1])
    rate_r = float(np.corrcoef(mr, pr)[0, 1])
    err = np.abs(pr - mr) * 100
    # does the per-clip ordering of the two measured orders match the model?
    order_ok = order_n = 0
    for name in {p[0] for p in pairs}:
        g = [x for x in pairs if x[0] == name]
        if len(g) == 2:
            order_n += 1
            (_, _, k1, n1, e1), (_, _, k2, n2, e2) = g
            order_ok += (k1 / n1 - k2 / n2) * (e1 - e2) > 0
    out += ["## 24 组复现：帧数口径与识别率口径", "",
            "| 口径 | 皮尔逊相关 | 平均绝对差 | 中位绝对差 | 最大绝对差 |", "| --- | --- | --- | --- | --- |",
            "| 帧数（calc26 原口径） | %.3f | — | — | — |" % cnt_r,
            "| 识别率（百分点） | %.3f | %.1f | %.1f | %.1f |" % (rate_r, err.mean(), statistics.median(err), err.max()), "",
            "同一段内两种顺序实测高低与模型高低一致的段：%d/%d。" % (order_ok, order_n), ""]

    # 2. bootstrap Delta per clip
    C.M = M_BOOT
    out += ["## 各段 Delta 的 bootstrap 区间（39.98 ms）", "",
            "| 段 | Delta 点估计 | 95% 区间 | 判据（按区间） | calc26 判据（按 ±0.02） | 实测 par | 实测 early |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    res = {"rate_r": rate_r, "count_r": cnt_r, "mae_pp": float(err.mean()), "delta": {}, "forecast": {}}
    for c in C.CLIPS:
        name, rows = c[0], data[c[0]]
        p = params[name]
        d0 = C.delta(p, C.sample_times(pools[name]), C.B0, forecast=p["qN"] is None)["delta"]
        ds = []
        for _ in range(NBOOT):
            r = resample(rows)
            pb = C.estimate(r)
            ds.append(C.delta(pb, C.sample_times(C.time_pool(r)), C.B0, forecast=pb["qN"] is None)["delta"])
        lo, hi = ci(ds)
        old = "持平" if abs(d0) <= C.TIE else ("par" if d0 > 0 else "early")
        kp, np_ = C.measured(rows, "par")
        ke, ne = C.measured(rows, "early")
        out.append("| %s | %+.3f | [%+.3f, %+.3f] | %s | %s | %s | %s |" % (
            name, d0, lo, hi, call(lo, hi, "par", "early"), old,
            "%d/%d" % (kp, np_) if np_ else "—", "%d/%d" % (ke, ne) if ne else "—"))
        res["delta"][name] = {"point": d0, "ci": [lo, hi]}

    # 3. forecast gap and measured gap on P3
    out += ["", "## P2 → P3 事前预测的区间", "",
            "预测差 = 预测 par − 预测 early（只重抽对应 P2 段）；实测差 = 实测 par − 实测 early（只重抽 P3 段，两种顺序各自重抽）。单位百分点。", "",
            "| P3 段 | 预测差 | 预测差 95% 区间 | 预测（按区间） | 实测差 | 实测差 95% 区间 | 实测（按区间） |",
            "| --- | --- | --- | --- | --- | --- | --- |"]
    for p3, p2 in C.P2_FOR_P3.items():
        def gap(rows):
            pb = C.estimate(rows)
            t = C.sample_times(C.time_pool(rows))
            return C.expected_rate("par", pb, t, C.B0, True) - C.expected_rate("early", pb, t, C.B0, True)
        g0 = gap(data[p2])
        gs = [gap(resample(data[p2])) for _ in range(NBOOT)]
        par = [r for r in data[p3] if r["mode"] == "par"]
        early = [r for r in data[p3] if r["mode"] == "early"]
        ok = lambda rs: np.mean([r["read"] and r["us"] / 1000.0 <= C.B0 for r in rs])  # noqa: E731
        m0 = ok(par) - ok(early)
        ms = [ok(resample(par)) - ok(resample(early)) for _ in range(NBOOT)]
        (glo, ghi), (mlo, mhi) = ci(gs), ci(ms)
        out.append("| %s | %+.1f | [%+.1f, %+.1f] | %s | %+.1f | [%+.1f, %+.1f] | %s |" % (
            p3, 100 * g0, 100 * glo, 100 * ghi, call(glo, ghi, "par", "early"),
            100 * m0, 100 * mlo, 100 * mhi, call(mlo, mhi, "par", "early")))
        res["forecast"][p3] = {"gap": g0, "ci": [glo, ghi], "measured": m0, "measured_ci": [mlo, mhi]}

    text = "\n".join(out) + "\n"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "robust26.md").write_text(text, encoding="utf-8")
    (ROOT / "results" / "robust26.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
