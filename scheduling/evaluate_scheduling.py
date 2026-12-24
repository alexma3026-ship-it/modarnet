"""Standalone reproduction of the asynchronous CPU--NPU scheduling evaluation.

Reads sanitized per-frame CSV logs from scheduling/logs/ and reproduces:
  1. Fixed overhead calibration (O0, H) from P1/P2 seq frames;
  2. In-sample timing model fit across all 24 live session--schedule pairs
     (MAE, Pearson correlation, and per-session ordering consistency);
  3. Retrospective P2 -> P3 cross-batch forecast across 5 frame budgets (20 cells);
  4. Causal online sliding-window rejection-sampling replay on P3 logs.

Usage:
    python scheduling/evaluate_scheduling.py
"""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"

B0 = 39.98
TIE = 0.02
BUDGETS = (25.0, 33.3, 39.98, 50.0, 66.7)
P3_IDS = ("P3_defocus", "P3_version2", "P3_paper_dim", "P3_lit_room")
P2_FOR_P3 = {
    "P3_defocus": "P2_defocus",
    "P3_version2": "P2_version2",
    "P3_paper_dim": "P2_paper_dim",
    "P3_lit_room": "P2_lit_room",
}
TIME_COLS = ("d", "g", "b", "cR", "n", "cN", "cNR")


def load_csv(session_id: str):
    rows = []
    with open(LOGS / f"{session_id}.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            item = {
                "mode": r["mode"],
                "read": int(r["read"]) == 1,
                "us": int(r["side_us"]),
            }
            for s in ("grid", "bi", "birect", "net", "netrect"):
                item[s] = int(r[s])
            for k in TIME_COLS:
                item[k] = None if r[k] == "" else float(r[k])
            rows.append(item)
    return rows


def rate(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def estimate(rows):
    p = {}
    g = [r for r in rows if r["grid"] >= 0]
    p["qG"] = rate(sum(r["grid"] == 1 for r in g), len(g))
    b = [r for r in g if r["grid"] == 0 and r["bi"] >= 0]
    p["qB"] = rate(sum(r["bi"] == 1 for r in b), len(b))
    rest = [r for r in b if r["bi"] == 0]
    rf = [r for r in rest if r["mode"] in ("rect", "par")]
    ef = [r for r in rest if r["mode"] == "early"]
    p["qR"] = rate(sum(r["birect"] == 1 for r in rf), len(rf))
    nr = [r for r in rf if r["birect"] == 0 and r["net"] >= 0]
    p["qN_notR"] = rate(sum(r["net"] == 1 for r in nr), len(nr))
    p["qN"] = rate(sum(r["net"] == 1 for r in ef), len(ef)) if ef else None
    rn = [r for r in ef if r["net"] == 0 and r["birect"] >= 0]
    p["qR_notN"] = rate(sum(r["birect"] == 1 for r in rn), len(rn)) if ef else None
    last = [r for r in rest if r["netrect"] >= 0]
    p["qNR"] = rate(sum(r["netrect"] == 1 for r in last), len(last))
    return p


def time_pool(rows, rng):
    mat = np.array([[np.nan if r[k] is None else r[k] for k in TIME_COLS] for r in rows] or [[0.0] * len(TIME_COLS)])
    for j in range(len(TIME_COLS)):
        col = mat[:, j]
        have = col[~np.isnan(col)]
        miss = np.isnan(col)
        col[miss] = rng.choice(have, miss.sum()) if have.size else 0.0
    return {k: mat[:, j] for j, k in enumerate(TIME_COLS)}


def calibrate_overhead(all_rows):
    rg, rb = [], []
    for rows in all_rows:
        for r in rows:
            if r["mode"] != "rect":
                continue
            if r["grid"] == 1:
                rg.append(r["us"] / 1000.0 - (r["d"] + r["g"]))
            elif r["bi"] == 1:
                rb.append(r["us"] / 1000.0 - (r["d"] + r["g"] + r["b"]))
    o0 = float(np.median(rg))
    return o0, float(np.median(rb)) - o0, len(rg), len(rb)


def sample_times(pool, o0, h, rng, m=40000):
    idx = rng.integers(0, len(pool["d"]), m)
    t = {k: v[idx] for k, v in pool.items()}
    t["o0"] = np.full(m, o0)
    t["h"] = np.full(m, h)
    return t


def completion(order, t):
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


def expected_rate(order, p, t, B, forecast=False):
    a_g, a, tR, tN, tNR = completion(order, t)
    qR, qNnR = p["qR"], p["qN_notR"]
    if order in ("rect", "par"):
        first, second = qR, (1 - qR) * qNnR
    else:
        if p["qN"] is not None and not forecast:
            qN, qRnN = p["qN"], p["qR_notN"]
        else:
            qN, qRnN = qNnR, qR
        first, second = qN, (1 - qN) * qRnN
    t1, t2 = (tR, tN) if order in ("rect", "par") else (tN, tR)
    heavy = first * (t1 <= B) + second * (t2 <= B) + (1 - first - second) * p["qNR"] * (tNR <= B)
    val = p["qG"] * (a_g <= B) + (1 - p["qG"]) * (p["qB"] * (a <= B) + (1 - p["qB"]) * heavy)
    return float(np.mean(val))


def measured(rows, order, B=B0):
    sel = [r for r in rows if r["mode"] == order]
    return sum(r["read"] and r["us"] / 1000.0 <= B for r in sel), len(sel)


def pick(v_par, v_early):
    if abs(v_par - v_early) <= TIE:
        return "tie"
    return "par" if v_par > v_early else "early"


def online_replay(rows, B, o0, h, W=20, stride=10, seed=120):
    rng = np.random.default_rng(seed)
    hits, n = 0, 0
    chosen = "early"
    for i, r in enumerate(rows):
        if i >= W and (i == W or (i - W) % stride == 0):
            hist = rows[i - W:i]
            if any(x["mode"] == "par" for x in hist) and any(x["mode"] == "early" for x in hist):
                p = estimate(hist)
                pool = time_pool(hist, rng)
                t = sample_times(pool, o0, h, rng, m=8000)
                rp = expected_rate("par", p, t, B)
                re = expected_rate("early", p, t, B)
                chosen = "par" if pick(rp, re) == "par" else "early"
        if r["mode"] == chosen:
            hits += int(r["read"] and r["us"] / 1000.0 <= B)
            n += 1
    return hits, n


def main():
    manifest = list(csv.DictReader(open(LOGS / "sessions_manifest.csv", encoding="utf-8")))
    live_ids = [m["session_id"] for m in manifest if m["batch"] in ("P1", "P2", "P3")]
    data = {sid: load_csv(sid) for sid in live_ids}
    o0, h, ng, nb = calibrate_overhead([data[sid] for sid in live_ids])
    print(f"Overhead calibration (P1/P2 seq): o0={o0:.2f} ms (n={ng}), h={h:.2f} ms (n={nb})")

    rng = np.random.default_rng(0)
    preds, obs = [], []
    rank_ok = 0
    for sid in live_ids:
        rows = data[sid]
        p = estimate(rows)
        pool = time_pool(rows, rng)
        t = sample_times(pool, o0, h, rng)
        pair = ("rect", "par") if sid.startswith(("P1", "P2")) else ("par", "early")
        pr, ob = [], []
        for mode in pair:
            h_m, n_m = measured(rows, mode, B0)
            ob.append(h_m / n_m)
            pr.append(expected_rate(mode, p, t, B0))
            preds.append(pr[-1])
            obs.append(ob[-1])
        rank_ok += int((pr[1] >= pr[0]) == (ob[1] >= ob[0]))

    mae = 100.0 * float(np.mean(np.abs(np.array(preds) - np.array(obs))))
    corr = float(np.corrcoef(preds, obs)[0, 1])
    print(f"In-sample fit (24 pairs): MAE={mae:.1f} pp, Pearson r={corr:.3f}, ranking={rank_ok}/12")

    # 20-cell P2 -> P3 static forecast vs online sliding-window (W=20, stride=10)
    fc_losses, sw_losses, early_losses = [], [], []
    for sid in P3_IDS:
        p3_rows = [r for r in data[sid] if r["mode"] in ("par", "early")]
        p2_rows = data[P2_FOR_P3[sid]]
        p2_p = estimate(p2_rows)
        p2_t = sample_times(time_pool(p2_rows, rng), o0, h, rng)
        for B in BUDGETS:
            hp, np_ = measured(p3_rows, "par", B)
            he, ne_ = measured(p3_rows, "early", B)
            rp, re = hp / np_, he / ne_
            best = max(rp, re)
            fc = pick(expected_rate("par", p2_p, p2_t, B, forecast=True),
                      expected_rate("early", p2_p, p2_t, B, forecast=True))
            fc_r = rp if fc == "par" else re
            hs, ns = online_replay(p3_rows, B, o0, h, W=20, stride=10, seed=120)
            sw_r = hs / ns
            fc_losses.append(100.0 * (best - fc_r))
            sw_losses.append(100.0 * (best - sw_r))
            early_losses.append(100.0 * (best - re))
    print(f"20-cell mean loss L: static P2={np.mean(fc_losses):.2f} pp | "
          f"online SW (W=20)={np.mean(sw_losses):.2f} pp | always-early={np.mean(early_losses):.2f} pp")


if __name__ == "__main__":
    main()
