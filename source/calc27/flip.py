"""T33: forecast the replay-to-live flip of calc12 / calc14 with the expected-read model.

calc12 timed every candidate step on every stored frame on the board and found
that the EgoQR order with a budget stop reads the most (62/97 on 002). calc14
then ran that order live against grid-then-net and it read 7/107 against 80/109.
Here the same per-frame step logs (calc12) are pushed through R(pi; B) with the
CPU times inflated by kappa and the NPU round trip left alone, and we ask
whether the model picks the winner in both regimes.

Inputs, all recorded before calc14 (2026-10-06 22:10):
  calc12/results/steps_003.csv, steps_002.csv  per-frame step times and reads (stored frames, kappa = 1)
  qr_research/data/preview_20261005/qr_side_time.txt  P0 live grid-then-net log, 2026-10-06 12:28
P0 gives the live kappa (grid_us over the calc12 grid median, per frame) and the
live NPU round trip. calc14/results/hilog_ab.txt is only read for the measured
outcome and, separately, for the kappa the EgoQR branch logged itself.

  python flip.py
Writes results/flip.md and results/flip.json.
"""
import csv
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
STEPS = BASE / "calc12" / "results"
P0 = BASE / "qr_research" / "data" / "preview_20261005" / "qr_side_time.txt"
AB = BASE / "calc14" / "results" / "hilog_ab.txt"
PAYLOAD = "RK3568-QR-01"
B = 39.98
EGO = ["crop", "inv", "s0.5", "s1.5", "s2", "s3", "grid", "clahe2", "clahe4", "dil", "ero", "net"]
# net-output decode on the CPU at kappa = 1: live median 1.6 ms (calc26, measure clip) / 1.84
C_NET_DEC = 1.6 / 1.84
KAPPAS = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
OVERHEADS = (0.0, 3.0)        # crop / resize / logging outside the step timers, ms at kappa = 1
K_DRAW = 400
RNG = np.random.default_rng(0)
LINE = re.compile(r"qr (side|ego) \d+ x \d+ (.*)$")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def load_steps(name):
    frames = {}
    with open(STEPS / f"steps_{name}.csv", encoding="utf-8") as fp:
        for r in csv.DictReader(fp):
            f = frames.setdefault(r["file"], {"d": int(r["direct_us"]) / 1000.0, "t": {}, "ok": {}})
            f["t"][r["step"]] = int(r["us"]) / 1000.0
            f["ok"][r["step"]] = r["ok"] == "1"
    return list(frames.values())


def p90(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(0.9 * len(xs)))]


def kv_lines(path, kind):
    out = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE.search(raw)
        if m and m.group(1) == kind:
            out.append(dict(p.split("=", 1) for p in m.group(2).split() if "=" in p))
    return out


def live_prior(grid_med):
    """kappa per located frame from P0 (grid_us / stored grid median), and the live NPU round trip."""
    rows = [r for r in kv_lines(P0, "side") if r.get("loc") == "1" and r.get("ok") == "0"]
    kap = np.array([int(r["grid_us"]) / 1000.0 / grid_med for r in rows if int(r.get("grid_us", "-1")) > 0])
    kap_d = np.array([int(r["direct_us"]) / 1000.0 for r in rows])
    npu = np.array([int(r["npu_us"]) / 1000.0 for r in rows if int(r.get("npu_us", "-1")) > 0])
    return kap, kap_d, npu, len(rows)


def run_frame(f, kappa, npu, over, cost, net_est):
    """In-budget read for grid-then-net (serial, no stop) and the EgoQR order with a budget stop."""
    t0 = (f["d"] + over) * kappa
    # grid then net, as in the original side path
    t = t0 + f["t"]["grid"] * kappa
    if f["ok"]["grid"]:
        gn = t <= B
    else:
        t += npu + C_NET_DEC * kappa
        gn = f["ok"]["net"] and t <= B
    # EgoQR order, skip the rest once the next step's estimate does not fit
    t, ego = t0, False
    for s in EGO:
        if s == "net":
            est, dt = net_est, npu + C_NET_DEC * kappa
        else:
            est, dt = cost[s] * kappa, f["t"][s] * kappa
        if t + est > B:
            break
        t += dt
        if f["ok"][s]:
            ego = t <= B
            break
    return gn, ego


def expected(frames, kappa_of, npu_pool, over, cost, net_est):
    """Mean in-budget read rate over frames and draws of (kappa, NPU round trip)."""
    gn = ego = 0.0
    for f in frames:
        ks = kappa_of(K_DRAW)
        ns = RNG.choice(npu_pool, K_DRAW)
        for k, n in zip(ks, ns):
            a, b = run_frame(f, k, n, over, cost, net_est)
            gn += a
            ego += b
    m = len(frames) * K_DRAW
    return gn / m, ego / m


def measured_ab():
    side = [r for r in kv_lines(AB, "side") if r.get("loc") == "1" and r.get("ok") == "0"]
    ego = [r for r in kv_lines(AB, "ego") if r.get("loc") == "1" and r.get("step") != "direct"]
    rd = lambda r: r.get("text") == PAYLOAD and int(r["side_us"]) <= B * 1000  # noqa: E731
    ratio = np.array([int(r["ratio100"]) / 100.0 for r in ego])
    return (sum(map(rd, side)), len(side)), (sum(map(rd, ego)), len(ego)), ratio


def pick(gn, ego, tie=0.02):
    return "持平" if abs(gn - ego) <= tie else ("EgoQR 卡预算" if ego > gn else "放大二值化 + 网络")


def main():
    sets = {"003": load_steps("003"), "002": load_steps("002")}
    sets["合并"] = sets["003"] + sets["002"]
    cost = {s: p90([f["t"][s] for f in sets["003"]]) for s in EGO}     # calc14 used the 003 p90
    grid_med = statistics.median(f["t"]["grid"] for f in sets["合并"])
    d_med = statistics.median(f["d"] for f in sets["合并"])
    kap, kap_d, npu_live, n_p0 = live_prior(grid_med)
    npu_stored = np.array([f["t"]["net"] - C_NET_DEC for f in sets["合并"]])
    net_est_live = p90(list(npu_live)) + C_NET_DEC * float(np.median(kap))
    (gk, gn_n), (ek, eg_n), ratio = measured_ab()

    out = ["# T33 存图到实时预览的顺序翻转：用 calc12 分步日志事前预测 calc14（calc27）", "",
           "由 `flip.py` 生成。q 与各步耗时取 calc12 存图逐帧分步日志（每帧每步都单独跑过，联合成败按帧保留，不需要独立近似）；"
           "CPU 步骤耗时乘以 κ，NPU 往返不乘。EgoQR 卡预算版的“下一步放不进就停”按 calc14 的实现：CPU 步骤估计为 003 的 90 分位 × κ，网络估计为往返 90 分位。"
           "读出要求在 %.2f ms 内。时间单位 ms。" % B, "",
           "事前输入只有两份，都早于 calc14（2026-10-06 22:10）：calc12 存图分步日志，与 P0 实时预览日志（2026-10-06 12:28，原来的旁路）。"
           "calc14 只用来取实测结果和事后核对 κ。", "",
           "## 事前估计的实时预览耗时倍数", "",
           "P0 定位到、直接失败 %d 帧。放大二值化 κ = P0 每帧 `grid_us` ÷ calc12 合并 145 帧的中位 %.2f ms：中位 %.2f，四分位 %.2f～%.2f，90 分位 %.2f。"
           "整帧直接解码 P0 中位 %.1f ms，calc12 中位 %.1f ms，比值 %.2f。P0 NPU 往返中位 %.1f ms（calc12 存图 %.1f ms），往返不随 κ 缩放。" % (
               n_p0, grid_med, np.median(kap), np.percentile(kap, 25), np.percentile(kap, 75), np.percentile(kap, 90),
               np.median(kap_d), d_med, np.median(kap_d) / d_med, np.median(npu_live), np.median(npu_stored)),
           "",
           "事后核对：calc14 EgoQR 支路在定位到的 %d 帧上自己记录的倍数 `ratio100`：中位 %.2f，四分位 %.2f～%.2f。" % (
               len(ratio), np.median(ratio), np.percentile(ratio, 25), np.percentile(ratio, 75)), ""]

    res = {"kappa_prior": {"median": float(np.median(kap)), "p25": float(np.percentile(kap, 25)),
                           "p75": float(np.percentile(kap, 75))},
           "kappa_calc14": float(np.median(ratio)), "measured": {"grid_net": [gk, gn_n], "ego": [ek, eg_n]},
           "sweep": [], "prior": []}

    out += ["## 预测：两个工况", "",
            "存图回放：κ = 1，NPU 用 calc12 存图耗时。实时预览：κ 按帧从 P0 经验分布抽样，NPU 往返从 P0 抽样。每帧抽 %d 次。" % K_DRAW, "",
            "| 帧来源 | 步骤外开销 | 工况 | 预测 放大二值化 + 网络 | 预测 EgoQR 卡预算 | 判据选择 |",
            "| --- | --- | --- | --- | --- | --- |"]
    for name, fr in sets.items():
        for over in OVERHEADS:
            g1, e1 = expected(fr, lambda k: np.ones(k), npu_stored, over, cost, p90(list(npu_stored)) + C_NET_DEC)
            g2, e2 = expected(fr, lambda k: RNG.choice(kap, k), npu_live, over, cost, net_est_live)
            for lab, g, e in (("存图回放 κ=1", g1, e1), ("实时预览 κ~P0", g2, e2)):
                out.append("| %s（%d 帧） | %.0f | %s | %.1f%% | %.1f%% | %s |" % (
                    name, len(fr), over, lab, 100 * g, 100 * e, pick(g, e)))
                res["prior"].append({"set": name, "over": over, "regime": lab, "grid_net": g, "ego": e})
    out += ["", "## 实测", "",
            "| 工况 | 放大二值化 + 网络 | EgoQR 卡预算 | 实测较优 |", "| --- | --- | --- | --- |",
            "| 存图回放（calc12，002 测试录像，表中数字为不限时与 39.98 ms 内同） | 38/97 (39.2%) | 62/97 (63.9%) | EgoQR 卡预算 |",
            "| 实时预览（calc14，%.2f ms 内） | %d/%d (%.1f%%) | %d/%d (%.1f%%) | %s |" % (
                B, gk, gn_n, 100 * gk / gn_n, ek, eg_n, 100 * ek / eg_n, pick(gk / gn_n, ek / eg_n)), ""]

    out += ["## κ 扫描（合并 145 帧，步骤外开销 3 ms，NPU 用 P0 往返）", "",
            "| κ | 放大二值化 + 网络 | EgoQR 卡预算 | 较优 |", "| --- | --- | --- | --- |"]
    for k in KAPPAS:
        g, e = expected(sets["合并"], lambda n, k=k: np.full(n, k), npu_live, 3.0, cost,
                        p90(list(npu_live)) + C_NET_DEC * k)
        out.append("| %.2f | %.1f%% | %.1f%% | %s |" % (k, 100 * g, 100 * e, pick(g, e)))
        res["sweep"].append({"kappa": k, "grid_net": g, "ego": e})
    cross = next((r["kappa"] for r in res["sweep"] if r["grid_net"] > r["ego"] + 0.02), None)
    out += ["", "放大二值化 + 网络首次明显较优（超过 2 个百分点）的 κ：%s。" % ("—" if cross is None else "%.2f" % cross), ""]

    # post hoc: which input was wrong
    fr = sets["合并"]
    g_o, e_o = expected(fr, lambda k: RNG.choice(ratio, k), npu_live, 3.0, cost, net_est_live)
    kd = float(np.median(kap_d) / d_med)
    g_d, e_d = expected(fr, lambda k: np.full(k, kd), npu_live, 3.0, cost, p90(list(npu_live)) + C_NET_DEC * kd)
    ego_rows = [r for r in kv_lines(AB, "ego") if r.get("loc") == "1" and r.get("step") != "direct"]
    side_rows = [r for r in kv_lines(AB, "side") if r.get("loc") == "1" and r.get("ok") == "0"]
    side_net = sum(r.get("net") == "1" and r.get("text") == PAYLOAD for r in side_rows)
    side_grid = sum(r.get("grid") == "1" and r.get("text") == PAYLOAD for r in side_rows)
    cheap = ("crop", "inv", "s0.5", "s1.5", "s2", "s3", "grid", "clahe2", "clahe4")
    ran_cheap = [r for r in ego_rows if r.get("text") == PAYLOAD and r.get("step") in cheap]
    st_cheap = sum(any(f["ok"][s] for s in cheap) for f in fr)
    st_grid = sum(f["ok"]["grid"] for f in fr)
    st_net = sum(f["ok"]["net"] and not f["ok"]["grid"] for f in fr)
    out += ["## 事后诊断：错在哪个输入", "",
            "以下只用于解释预测为何失败，不算预测。", "",
            "| κ 的来源 | 预测 放大二值化 + 网络 | 预测 EgoQR 卡预算 | 判据选择 |", "| --- | --- | --- | --- |",
            "| 事前：P0 放大二值化每帧耗时比（中位 %.2f） | 见上表 37.3%% | 49.9%% | EgoQR 卡预算 |" % np.median(kap),
            "| 事后：P0 整帧直接解码耗时比（固定 640×480 输入，%.2f） | %.1f%% | %.1f%% | %s |" % (kd, 100 * g_d, 100 * e_d, pick(g_d, e_d)),
            "| 事后：calc14 EgoQR 支路自记倍数（按帧抽样，中位 %.2f） | %.1f%% | %.1f%% | %s |" % (
                np.median(ratio), 100 * g_o, 100 * e_o, pick(g_o, e_o)), "",
            "各步识别率，存图（calc12 合并 145 帧）对实时预览（calc14）：", "",
            "| 量 | 存图 | 实时预览 |", "| --- | --- | --- |",
            "| 放大二值化读出 | %d/%d (%.1f%%) | %d/%d (%.1f%%)（原来的旁路） |" % (
                st_grid, len(fr), 100 * st_grid / len(fr), side_grid, len(side_rows), 100 * side_grid / len(side_rows)),
            "| 放大二值化失败后网络读出 | %d/%d (%.1f%%) | %d/%d (%.1f%%)（原来的旁路） |" % (
                st_net, len(fr) - st_grid, 100 * st_net / (len(fr) - st_grid), side_net, len(side_rows) - side_grid,
                100 * side_net / max(1, len(side_rows) - side_grid)),
            "| 网络之前的 9 个低开销步骤任一读出 | %d/%d (%.1f%%) | 跑到即读出的 %d 帧 / %d（EgoQR 支路，受截停影响） |" % (
                st_cheap, len(fr), 100 * st_cheap / len(fr), len(ran_cheap), len(ego_rows)), ""]
    res["post_hoc"] = {"kappa_direct": kd, "direct": [g_d, e_d], "calc14_ratio": [g_o, e_o],
                       "stored": {"grid": st_grid, "net_after_grid": st_net, "cheap_any": st_cheap, "n": len(fr)},
                       "live": {"grid": side_grid, "net": side_net, "n": len(side_rows)}}

    text = "\n".join(out) + "\n"
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "flip.md").write_text(text, encoding="utf-8")
    (ROOT / "results" / "flip.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
