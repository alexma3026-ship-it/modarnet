"""Block-resampled intervals and timing analyses from RK3568/OpenHarmony live-preview logs.

Computes, besides the in-frame reads of every schedule in each live session:
  1. P2 timing-session frame counts (528 located / 487 prefix-failed vs. 536) and medians;
  2. Per-session and per-schedule processing intervals and post-timeout skipped frames;
  3. Consecutive-frame circular block-resampled 95% CIs (L = 1, 10, 20) for all live
     comparisons and the 12-session Delta timing-model bootstrap;
  4. Prefix-separated comparison of par vs. early across all five deadlines
     (25, 33.3, 39.98, 50, 66.7 ms), including 20-cell policy losses and W=20
     causal sliding-window replay on prefix-failed frames;
  5. Indirect time-to-first-read (TTFR) estimates from interleaved logs
     (geometric med_dt/p and empirical correlated waiting-time estimates).

Usage:
    python scheduling/block_intervals.py [--json-out out.json]
"""
import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BUDGET_US = 39980
B0 = 39.98
BUDGETS = (25.0, 33.3, 39.98, 50.0, 66.7)
N_BOOT = 5000
LINE = re.compile(
    r"^\d\d-\d\d (\d\d:\d\d:\d\d\.\d+).*?qr (side|ego|rect) (?:mode=(\w+) )?(\d+) x (\d+) (.*)$"
)

CLIPS = [
    ("P1_near_to_far", "P1", "Near-to-far (3 clips)", "qr_live16.txt", "20:18:40", "20:21:10", "RK3568-QR-01"),
    ("P2_lit_room",    "P2", "Lit room",              "qr_live19.txt", "13:10:25", "13:11:31", "RK3568-QR-01"),
    ("P2_dim_room",    "P2", "Dim room",              "qr_live20.txt", "13:19:22", "13:20:24", "RK3568-QR-01"),
    ("P2_blurred",     "P2", "Blurred code",          "qr_live23.txt", "13:54:48", "13:56:05", "RK3568-QR-01"),
    ("P2_far_small",   "P2", "Far small code",        "qr_live25.txt", "14:04:54", "14:06:14", "RK3568-QR-01"),
    ("P2_paper_dim",   "P2", "Paper, dim",            "qr_live28.txt", "14:37:47", "14:38:51", "RK3568-QR-01"),
    ("P2_new_content", "P2", "New content",           "qr_live34.txt", "14:58:32", "14:59:38", "T4-CONTENT-01"),
    ("P2_version2",    "P2", "Version 2",             "qr_live35.txt", "15:02:02", "15:03:06", "T4-VERSION-02"),
    ("P3_blurred",     "P3", "Blurred code",          "qr_live37.txt", "15:52:11.580", "15:53:14.610", "RK3568-QR-01"),
    ("P3_version2",    "P3", "Version 2",             "qr_live37.txt", "15:56:10.082", "15:57:16.503", "T4-VERSION-02"),
    ("P3_paper_dim",   "P3", "Paper, dim",            "qr_live37.txt", "16:00:23.935", "16:01:43.117", "RK3568-QR-01"),
    ("P3_lit_room",    "P3", "Lit room",              "qr_live37.txt", "16:04:35.706", "16:06:03.650", "RK3568-QR-01"),
]

P3_IDS = ("P3_blurred", "P3_version2", "P3_paper_dim", "P3_lit_room")
P2_FOR_P3 = {
    "P3_blurred": "P2_blurred",
    "P3_version2": "P2_version2",
    "P3_paper_dim": "P2_paper_dim",
    "P3_lit_room": "P2_lit_room",
}
TIME_KEYS = ("direct_us", "grid_us", "bi_us", "birect_us", "npu_us", "net_us", "netrect_us")
SHORT = {
    "direct_us": "d", "grid_us": "g", "bi_us": "b", "birect_us": "cR",
    "npu_us": "n", "net_us": "cN", "netrect_us": "cNR",
}
# Fixed overheads calibrated on P1/P2 seq frames (criterion.py / evaluate_scheduling.py)
O0_MS = 1.24
H_MS = 4.39


def seconds(t_str):
    h, m, s = t_str.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def parse_file(path):
    rows = []
    for raw in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        m = LINE.match(raw)
        if not m:
            continue
        t = seconds(m.group(1))
        kind = m.group(2)
        mode = m.group(3) if kind == "rect" else kind
        kv = dict(p.split("=", 1) for p in m.group(6).split() if "=" in p)
        direct = (kv.get("step") == "direct") if kind == "ego" else (kv.get("ok") == "1")
        row = {
            "ts": m.group(1),
            "t": t,
            "kind": kind,
            "mode": mode,
            "loc": kv.get("loc") == "1",
            "direct": direct,
            "text": kv.get("text", ""),
            "us": int(kv.get("side_us", "-1")),
            "grid": int(kv.get("grid", "-1")),
            "bi": int(kv.get("bi", "-1")),
            "birect": int(kv.get("birect", "-1")),
            "net": int(kv.get("net", "-1")),
            "netrect": int(kv.get("netrect", "-1")),
        }
        for k in TIME_KEYS:
            v = int(kv.get(k, "-1"))
            row[SHORT[k]] = v / 1000.0 if v >= 0 else None
        rows.append(row)
    return rows


def load_all_clips(live_dir):
    cache = {}
    clip_all = {}
    clip_elig = {}
    for cid, batch, scene, fn, a, b, payload in CLIPS:
        if fn not in cache:
            cache[fn] = parse_file(live_dir / fn)
        t0, t1 = seconds(a), seconds(b)
        rows = []
        elig = []
        for r in cache[fn]:
            if not (t0 <= r["t"] <= t1) or r["mode"] == "measure":
                continue
            r2 = dict(r)
            r2["read"] = (r["text"] == payload)
            r2["pfail"] = (r["grid"] == 0 and r["bi"] == 0)
            for s in ("grid", "bi", "birect", "net", "netrect"):
                v = r[s]
                r2[s + "_ok"] = -1 if v < 0 else int(v == 1 and r2["read"])
            rows.append(r2)
            if r2["loc"] and not r2["direct"]:
                elig.append(r2)
        clip_all[cid] = rows
        clip_elig[cid] = elig
    return clip_all, clip_elig


# ---------------------------------------------------------------------------
# 1. P2 timing session (qr_live36.txt)
# ---------------------------------------------------------------------------
def analyze_p2_timing(live_dir):
    rows = [r for r in parse_file(live_dir / "qr_live36.txt") if r["mode"] == "measure"]
    w_exact = [r for r in rows if seconds("15:08:12") <= r["t"] <= seconds("15:09:16")]
    w_incl = [r for r in rows if seconds("15:08:12") <= r["t"] < seconds("15:09:17")]

    def summarize(grp):
        loc = [r for r in grp if r["loc"]]
        elig = [r for r in loc if not r["direct"]]
        pfail = [r for r in elig if r["grid"] == 0 and r["bi"] == 0]
        meds = {}
        for k in ("d", "g", "b", "cR", "n", "cN", "cNR"):
            vals = [r[k] for r in elig if r[k] is not None]
            meds[k] = round(st.median(vals), 3) if vals else None
        meds["side_ms"] = round(st.median(r["us"] / 1000.0 for r in elig), 3)
        # Reorder into early: T_R_early = max(d+g+b, d+n) + cN + cR (without/with O0, H)
        over_raw = 0
        over_oh = 0
        for r in elig:
            if None in (r["d"], r["g"], r["b"], r["n"], r["cN"], r["cR"]):
                continue
            t_raw = max(r["d"] + r["g"] + r["b"], r["d"] + r["n"]) + r["cN"] + r["cR"]
            t_oh = max(r["d"] + O0_MS + r["g"] + H_MS + r["b"], r["d"] + O0_MS + r["n"]) + r["cN"] + r["cR"]
            over_raw += (t_raw > B0)
            over_oh += (t_oh > B0)
        pfail_meds = {
            k: round(st.median(r[k] for r in pfail if r[k] is not None), 3)
            for k in ("d", "g", "b", "cR", "n", "cN", "cNR")
        }
        return {
            "total": len(grp),
            "located": len(loc),
            "direct_ok": len(loc) - len(elig),
            "eligible": len(elig),
            "prefix_failed": len(pfail),
            "medians_elig_ms": meds,
            "medians_pfail_ms": pfail_meds,
            "early_trailing_R_over_B_raw_pct": round(100.0 * over_raw / len(elig), 1),
            "early_trailing_R_over_B_oh_pct": round(100.0 * over_oh / len(elig), 1),
        }

    return {
        "window_150812_150916_exact": summarize(w_exact),
        "window_150812_150916_incl_last_sec": summarize(w_incl),
    }


# ---------------------------------------------------------------------------
# 2. Per-schedule processing intervals & post-timeout skipped frames
# ---------------------------------------------------------------------------
def analyze_intervals(clip_all, live_dir):
    per_session = {}
    by_mode = {}
    all_over, all_under = [], []
    elig_over, elig_under = [], []
    p23_dts = []
    all_dts = []

    for cid, batch, scene, fn, a, b, payload in CLIPS:
        rows = clip_all[cid]
        dts = []
        for i in range(1, len(rows)):
            dt = (rows[i]["t"] - rows[i - 1]["t"]) * 1000.0
            if 0.0 < dt < 1000.0:
                dts.append(dt)
                all_dts.append(dt)
                if batch in ("P2", "P3"):
                    p23_dts.append(dt)
                prev = rows[i - 1]
                by_mode.setdefault(prev["mode"], []).append(dt)
                if prev["us"] > BUDGET_US:
                    all_over.append(dt)
                elif prev["us"] >= 0:
                    all_under.append(dt)
                if prev["loc"] and not prev["direct"]:
                    if prev["us"] > BUDGET_US:
                        elig_over.append(dt)
                    elif prev["us"] >= 0:
                        elig_under.append(dt)
        dur = rows[-1]["t"] - rows[0]["t"] if len(rows) > 1 else 0.0
        dts_s = sorted(dts)
        per_session[cid] = {
            "frames": len(rows),
            "dur_s": round(dur, 1),
            "fps": round(len(rows) / dur, 2) if dur > 0 else 0.0,
            "n_intervals": len(dts),
            "med_dt_ms": round(st.median(dts), 1),
            "p90_dt_ms": round(dts_s[int(0.9 * len(dts_s))], 1),
        }

    def summarize_dts(vs):
        skips = [max(0, round(d / B0) - 1) for d in vs]
        return {
            "n": len(vs),
            "med_ms": round(st.median(vs), 1),
            "mean_ms": round(st.mean(vs), 1),
            "pct_gt_60ms": round(100.0 * sum(d > 60.0 for d in vs) / len(vs), 1),
            "pct_gt_100ms": round(100.0 * sum(d > 100.0 for d in vs) / len(vs), 1),
            "mean_est_skips": round(st.mean(skips), 2),
        }

    return {
        "per_session": per_session,
        "p2_p3_in_window": summarize_dts(p23_dts),
        "p1_p2_p3_in_window": summarize_dts(all_dts),
        "after_schedule": {m: summarize_dts(vs) for m, vs in sorted(by_mode.items())},
        "all_frames_after_in_budget": summarize_dts(all_under),
        "all_frames_after_over_budget": summarize_dts(all_over),
        "eligible_after_in_budget": summarize_dts(elig_under),
        "eligible_after_over_budget": summarize_dts(elig_over),
    }


# ---------------------------------------------------------------------------
# 3. Circular block-resampled 95% CIs
# ---------------------------------------------------------------------------
def block_diff_ci(session_rows_list, mode_a, mode_b, B, L, rng, prefix_fail_only=False):
    pre = []
    for rows in session_rows_list:
        sub = [
            r for r in rows
            if r["mode"] in (mode_a, mode_b) and (not prefix_fail_only or r["pfail"])
        ]
        if not sub:
            continue
        ma = np.array([r["mode"] == mode_a for r in sub], dtype=bool)
        ok = np.array([r["read"] and r["us"] <= B * 1000.0 for r in sub], dtype=float)
        if ma.any() and (~ma).any():
            pre.append((ma, ok, len(sub)))
    a_all = np.concatenate([ok[ma] for ma, ok, _ in pre])
    b_all = np.concatenate([ok[~ma] for ma, ok, _ in pre])
    pt = 100.0 * (a_all.mean() - b_all.mean())
    diffs = []
    for _ in range(N_BOOT):
        aa, bb = [], []
        for ma, ok, n in pre:
            if L == 1:
                ia = np.where(ma)[0]
                ib = np.where(~ma)[0]
                aa.append(ok[rng.choice(ia, len(ia))])
                bb.append(ok[rng.choice(ib, len(ib))])
            else:
                k = -(-n // L)
                starts = rng.integers(0, n, k)
                idx = ((starts[:, None] + np.arange(L)) % n).ravel()[:n]
                mi = ma[idx]
                oi = ok[idx]
                if mi.any() and (~mi).any():
                    aa.append(oi[mi])
                    bb.append(oi[~mi])
        if aa and bb:
            diffs.append(100.0 * (np.concatenate(aa).mean() - np.concatenate(bb).mean()))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "a_ok": int(a_all.sum()), "a_n": len(a_all),
        "b_ok": int(b_all.sum()), "b_n": len(b_all),
        "diff_pp": round(float(pt), 2),
        "lo": round(float(lo), 1),
        "hi": round(float(hi), 1),
    }


def analyze_block_cis(clip_elig):
    rng = np.random.default_rng(0)
    p12 = [clip_elig[c[0]] for c in CLIPS if c[1] in ("P1", "P2")]
    p3 = [clip_elig[c[0]] for c in CLIPS if c[1] == "P3"]

    out = {"pooled": {}, "per_session_par_vs_orig": {}, "p3_early_vs_orig": {}}
    for name, grp, ma, mb in (
        ("P1_P2_par_minus_orig", p12, "par", "side"),
        ("P3_par_minus_orig", p3, "par", "side"),
        ("P3_early_minus_orig", p3, "early", "side"),
        ("P3_early_minus_par", p3, "early", "par"),
    ):
        out["pooled"][name] = {
            f"L{L}": block_diff_ci(grp, ma, mb, B0, L, rng) for L in (1, 10, 20)
        }

    for cid, batch, *_ in CLIPS:
        out["per_session_par_vs_orig"][cid] = {
            f"L{L}": block_diff_ci([clip_elig[cid]], "par", "side", B0, L, rng) for L in (1, 10, 20)
        }
    for cid in P3_IDS:
        out["p3_early_vs_orig"][cid] = {
            f"L{L}": block_diff_ci([clip_elig[cid]], "early", "side", B0, L, rng) for L in (1, 10, 20)
        }
    return out


# ---------------------------------------------------------------------------
# 3b & 4. Timing model, Delta block bootstrap, multi-budget prefix separation,
#         and W=20 sliding window on prefix-failed frames
# ---------------------------------------------------------------------------
def estimate_params(rows):
    def rate(num, den):
        return (num / den) if den else 0.0

    g = [r for r in rows if r["grid_ok"] >= 0]
    b = [r for r in g if r["grid_ok"] == 0 and r["bi_ok"] >= 0]
    rest = [r for r in b if r["bi_ok"] == 0]
    rf = [r for r in rest if r["mode"] in ("rect", "par")]
    ef = [r for r in rest if r["mode"] == "early"]
    nr = [r for r in rf if r["birect_ok"] == 0 and r["net_ok"] >= 0]
    rn = [r for r in ef if r["net_ok"] == 0 and r["birect_ok"] >= 0]
    last = [r for r in rest if r["netrect_ok"] >= 0]
    return {
        "qG": rate(sum(r["grid_ok"] == 1 for r in g), len(g)),
        "qB": rate(sum(r["bi_ok"] == 1 for r in b), len(b)),
        "qR": rate(sum(r["birect_ok"] == 1 for r in rf), len(rf)),
        "qN_notR": rate(sum(r["net_ok"] == 1 for r in nr), len(nr)),
        "qN": rate(sum(r["net_ok"] == 1 for r in ef), len(ef)) if ef else None,
        "qR_notN": rate(sum(r["birect_ok"] == 1 for r in rn), len(rn)) if ef else None,
        "qNR": rate(sum(r["netrect_ok"] == 1 for r in last), len(last)),
    }


def sample_times(rows, rng, m_draws):
    keys = ("d", "g", "b", "cR", "n", "cN", "cNR")
    cols = {k: np.array([r[k] for r in rows if r[k] is not None], dtype=float) for k in keys}
    # Fall back to 0 if a step never ran in a short window
    for k in keys:
        if len(cols[k]) == 0:
            cols[k] = np.array([0.0])
    n = len(rows)
    idx = rng.integers(0, n, m_draws)
    out = {}
    for k in keys:
        arr = np.array([rows[i][k] if rows[i][k] is not None else np.nan for i in range(n)], dtype=float)
        vals = arr[idx]
        miss = np.isnan(vals)
        if miss.any():
            vals[miss] = rng.choice(cols[k], int(miss.sum()))
        out[k] = vals
    return out


def expected_rates(p, t, B, forecast=False):
    """Returns (r_par, r_early, delta_par_minus_early)."""
    d, g, b, cR, n, cN, cNR = (t[k] for k in ("d", "g", "b", "cR", "n", "cN", "cNR"))
    u = d + O0_MS
    a = u + g + H_MS + b
    tG = u + g
    tB = a
    tNPU = u + n

    # par
    tR_p = np.maximum(a + cR, tNPU)
    tN_p = np.maximum(a + cR, tNPU) + cN
    tNR_p = tN_p + cNR

    # early
    tN_e = np.maximum(a, tNPU) + cN
    tR_e = tN_e + cR
    tNR_e = tR_e + cNR

    qG, qB, qR, qNR = p["qG"], p["qB"], p["qR"], p["qNR"]
    if forecast or p["qN"] is None:
        qN = p["qN_notR"]
        qN_notR = p["qN_notR"]
        qR_notN = qR
    else:
        qN = p["qN"]
        qN_notR = p["qN_notR"]
        qR_notN = p["qR_notN"]

    FG = (tG <= B).mean()
    FB = (tB <= B).mean()
    FR = (tR_p <= B).mean()
    FRN = (tN_p <= B).mean()
    FNR_p = (tNR_p <= B).mean()
    FN = (tN_e <= B).mean()
    FNR = (tR_e <= B).mean()
    FNR_e = (tNR_e <= B).mean()

    pref = qG * FG + (1 - qG) * qB * FB
    rem = (1 - qG) * (1 - qB)

    h_par = qR * FR + (1 - qR) * qN_notR * FRN + (1 - qR) * (1 - qN_notR) * qNR * FNR_p
    h_ear = qN * FN + (1 - qN) * qR_notN * FNR + (1 - qN) * (1 - qR_notN) * qNR * FNR_e
    delta = (
        qR * FR + (1 - qR) * qN_notR * FRN
        - qN * FN - (1 - qN) * qR_notN * FNR
    )
    return pref + rem * h_par, pref + rem * h_ear, delta


def analyze_delta_block_boot(clip_elig):
    """Compare 12-session Delta 95% CIs under L=1 vs L=10 vs L=20 block resampling."""
    out = {}
    for L in (1, 10, 20):
        rng = np.random.default_rng(7)
        excl_par, excl_early, spans = 0, 0, 0
        sess = {}
        for cid, batch, *_ in CLIPS:
            rows = [r for r in clip_elig[cid] if r["mode"] in ("rect", "par", "early")]
            n = len(rows)
            ds = []
            for _ in range(300):
                if L == 1:
                    idx = rng.integers(0, n, n)
                else:
                    k = -(-n // L)
                    starts = rng.integers(0, n, k)
                    idx = ((starts[:, None] + np.arange(L)) % n).ravel()[:n]
                sample = [rows[int(i)] for i in idx]
                p = estimate_params(sample)
                t = sample_times(sample, rng, 4000)
                _, _, delta = expected_rates(p, t, B0, forecast=(batch != "P3"))
                ds.append(100.0 * delta)
            lo, hi = np.percentile(ds, [2.5, 97.5])
            if lo > 0:
                excl_par += 1
                sign = "par"
            elif hi < 0:
                excl_early += 1
                sign = "early"
            else:
                spans += 1
                sign = "span0"
            sess[cid] = {"lo": round(float(lo), 1), "hi": round(float(hi), 1), "sign": sign}
        out[f"L{L}"] = {"excl_par": excl_par, "excl_early": excl_early, "spans_zero": spans, "sessions": sess}
    return out


def pick_label(r_par, r_early):
    if abs(r_par - r_early) <= 0.02:
        return "="
    return "R" if r_par > r_early else "N"


def analyze_multibudget_and_window(clip_elig):
    rng = np.random.default_rng(0)
    # P2 forecast and in-sample labels (recomputed directly via Monte Carlo for exactness)
    p2_labels = {}
    in_labels = {}
    mc_rng = np.random.default_rng(0)
    for s in P3_IDS:
        p2_rows = [r for r in clip_elig[P2_FOR_P3[s]] if r["mode"] in ("rect", "par")]
        p3_rows = [r for r in clip_elig[s] if r["mode"] in ("par", "early")]
        p2_p = estimate_params(p2_rows)
        p2_t = sample_times(p2_rows, mc_rng, 40000)
        p3_p = estimate_params(p3_rows)
        p3_t = sample_times(p3_rows, mc_rng, 40000)
        p2_labels[s], in_labels[s] = {}, {}
        for B in BUDGETS:
            rp2, re2, _ = expected_rates(p2_p, p2_t, B, forecast=True)
            rpi, rei, _ = expected_rates(p3_p, p3_t, B, forecast=False)
            p2_labels[s][B] = pick_label(rp2, re2)
            in_labels[s][B] = pick_label(rpi, rei)

    cells = {}
    losses = {
        "full": {k: [] for k in ("p2", "early", "par", "in")},
        "pfail": {k: [] for k in ("p2", "early", "par", "in")},
    }
    matches = {
        "full": {k: 0 for k in ("p2", "early", "par", "in")},
        "pfail": {k: 0 for k in ("p2", "early", "par", "in")},
    }

    for s in P3_IDS:
        rows = [r for r in clip_elig[s] if r["mode"] in ("par", "early")]
        cells[s] = {}
        for B in BUDGETS:
            full_ci = {f"L{L}": block_diff_ci([rows], "early", "par", B, L, rng, False) for L in (1, 10, 20)}
            pf_ci = {f"L{L}": block_diff_ci([rows], "early", "par", B, L, rng, True) for L in (1, 10, 20)}

            for kind, ci_d in (("full", full_ci["L10"]), ("pfail", pf_ci["L10"])):
                re = 100.0 * ci_d["a_ok"] / ci_d["a_n"]
                rp = 100.0 * ci_d["b_ok"] / ci_d["b_n"]
                best = max(re, rp)
                lab = "=" if abs(re - rp) <= 2.0 else ("N" if re > rp else "R")
                for pol, pred in (
                    ("p2", p2_labels[s][B]),
                    ("early", "N"),
                    ("par", "R"),
                    ("in", in_labels[s][B]),
                ):
                    chosen = "R" if pred == "R" else "N"
                    losses[kind][pol].append(best - (rp if chosen == "R" else re))
                    if pred == lab:
                        matches[kind][pol] += 1

            cells[s][str(B)] = {
                "p2_pred": p2_labels[s][B],
                "in_pred": in_labels[s][B],
                "full": full_ci,
                "pfail": pf_ci,
            }

    # Causal sliding window (W in {16, 20, 30, 40}, stride=W//2, cold_start='early')
    # Evaluated on BOTH full-path and prefix-failed scored frames
    window_res = {}
    for W in (16, 20, 30, 40):
        stride = W // 2
        w_full_all, w_full_post = [], []
        w_pf_all, w_pf_post = [], []
        w_pf_50 = []
        for s in P3_IDS:
            rows = [r for r in clip_elig[s] if r["mode"] in ("par", "early")]
            for B in BUDGETS:
                wrng = np.random.default_rng(42)
                chosen = "early"
                f_hits = f_n = fp_hits = fp_n = 0
                pf_hits = pf_n = pfp_hits = pfp_n = 0
                for i, r in enumerate(rows):
                    if i >= W and (i == W or (i - W) % stride == 0):
                        hist = rows[i - W:i]
                        if any(x["mode"] == "par" for x in hist) and any(x["mode"] == "early" for x in hist):
                            p = estimate_params(hist)
                            t = sample_times(hist, wrng, 8000)
                            rp, re, _ = expected_rates(p, t, B, forecast=False)
                            lab = pick_label(rp, re)
                            chosen = "par" if lab == "R" else "early"
                        else:
                            chosen = "early"
                    elif i < W:
                        chosen = "early"
                    if r["mode"] == chosen:
                        ok = int(r["read"] and r["us"] <= B * 1000.0)
                        f_hits += ok
                        f_n += 1
                        if i >= W:
                            fp_hits += ok
                            fp_n += 1
                        if r["pfail"]:
                            pf_hits += ok
                            pf_n += 1
                            if i >= W:
                                pfp_hits += ok
                                pfp_n += 1

                # Per-cell oracle on full and prefix-failed (all frames & post-warmup frames)
                def oracle(sub, pf_only):
                    e_r = [x for x in sub if x["mode"] == "early" and (not pf_only or x["pfail"])]
                    p_r = [x for x in sub if x["mode"] == "par" and (not pf_only or x["pfail"])]
                    re_ = 100.0 * sum(x["read"] and x["us"] <= B * 1000.0 for x in e_r) / len(e_r)
                    rp_ = 100.0 * sum(x["read"] and x["us"] <= B * 1000.0 for x in p_r) / len(p_r)
                    return max(re_, rp_)

                w_full_all.append(oracle(rows, False) - 100.0 * f_hits / f_n)
                w_full_post.append(oracle(rows[W:], False) - 100.0 * fp_hits / fp_n)
                pf_loss_all = oracle(rows, True) - 100.0 * pf_hits / pf_n
                w_pf_all.append(pf_loss_all)
                if pfp_n > 0:
                    w_pf_post.append(oracle(rows[W:], True) - 100.0 * pfp_hits / pfp_n)
                if B == 50.0:
                    w_pf_50.append(pf_loss_all)

        window_res[f"W{W}"] = {
            "full_mean_L": round(float(np.mean(w_full_all)), 2),
            "full_max_L": round(float(np.max(w_full_all)), 2),
            "full_post_mean_L": round(float(np.mean(w_full_post)), 2),
            "pfail_mean_L": round(float(np.mean(w_pf_all)), 2),
            "pfail_max_L": round(float(np.max(w_pf_all)), 2),
            "pfail_post_mean_L": round(float(np.mean(w_pf_post)), 2),
            "pfail_50ms_mean_L": round(float(np.mean(w_pf_50)), 2),
        }

    summary = {}
    for kind in ("full", "pfail"):
        summary[kind] = {
            pol: {
                "mean_L": round(float(np.mean(losses[kind][pol])), 2),
                "max_L": round(float(np.max(losses[kind][pol])), 2),
                "exact_match": f"{matches[kind][pol]}/20",
            }
            for pol in ("p2", "early", "par", "in")
        }

    return {"cells": cells, "policy_summary": summary, "sliding_window": window_res}


# ---------------------------------------------------------------------------
# 5. Indirect Time-to-First-Read (TTFR) estimates from interleaved logs
# ---------------------------------------------------------------------------
def analyze_ttfr(clip_all, clip_elig):
    """Estimate expected time to first in-frame read if each schedule ran continuously.

    Because live sessions interleave schedules, we report two indirect estimates
    scaled by each session's median processed-frame interval (med_dt):
      - geometric: med_dt / p, assuming i.i.d. eligible frames with read rate p;
      - empirical correlated wait: starting at each eligible frame i of schedule m,
        the number of own-schedule eligible frames k_i >= 1 until the next in-frame
        read (censored runs that reach session end without a read are tracked
        separately), multiplied by med_dt.
    """
    out = {}
    for cid, batch, scene, *_ in CLIPS:
        rows = clip_all[cid]
        dts = [
            (rows[i]["t"] - rows[i - 1]["t"]) * 1000.0
            for i in range(1, len(rows))
            if 0.0 < (rows[i]["t"] - rows[i - 1]["t"]) < 1.0
        ]
        med_dt = st.median(dts)
        sess = {"med_dt_ms": round(med_dt, 1), "schedules": {}}
        for md in ("side", "ego", "rect", "par", "early"):
            sub = [r for r in clip_elig[cid] if r["mode"] == md]
            if not sub:
                continue
            ok = [bool(r["read"] and r["us"] <= BUDGET_US) for r in sub]
            p = sum(ok) / len(ok)
            geom_ms = round(med_dt / p, 0) if p > 0 else None
            # Empirical wait in own-schedule frames from each eligible frame to next read
            waits = []
            censored = 0
            for i in range(len(ok)):
                found = None
                for j in range(i, len(ok)):
                    if ok[j]:
                        found = j - i + 1
                        break
                if found is None:
                    censored += 1
                else:
                    waits.append(found)
            sess["schedules"][md] = {
                "n_elig": len(sub),
                "read_rate_pct": round(100.0 * p, 1),
                "geom_frames": round(1.0 / p, 2) if p > 0 else None,
                "geom_ttfr_ms": int(geom_ms) if geom_ms is not None else None,
                "emp_med_wait_frames": round(float(np.median(waits)), 1) if waits else None,
                "emp_p90_wait_frames": round(float(np.percentile(waits, 90)), 1) if waits else None,
                "emp_med_ttfr_ms": int(round(float(np.median(waits)) * med_dt)) if waits else None,
                "emp_p90_ttfr_ms": int(round(float(np.percentile(waits, 90)) * med_dt)) if waits else None,
                "censored_tail_frames": censored,
            }
        out[cid] = sess
    return out


# ---------------------------------------------------------------------------
# 6. Relaxed-deadline sensitivity (orig, ego, seq, par, early at 39.98..120 ms)
# ---------------------------------------------------------------------------
def analyze_deadline_sensitivity(clip_elig):
    """Re-score orig and all enhanced schedules across relaxed deadlines matching
    observed processed-frame intervals (39.98, 50, 66.7, 80, 120 ms, and no cutoff).
    """
    rng = np.random.default_rng(0)
    deadlines = (39.98, 50.0, 66.7, 80.0, 120.0, 1e6)
    p12 = [clip_elig[c[0]] for c in CLIPS if c[1] in ("P1", "P2")]
    p3 = [clip_elig[c[0]] for c in CLIPS if c[1] == "P3"]
    out = {"P1_P2_pooled": {}, "P3_pooled": {}, "P3_per_session": {}}

    for grp_key, grp, modes in (
        ("P1_P2_pooled", p12, ("side", "ego", "rect", "par")),
        ("P3_pooled", p3, ("side", "par", "early")),
    ):
        for B in deadlines:
            lbl = "inf" if B > 1000 else f"{B:.2f}"
            entry = {}
            for m in modes:
                rs = [r for sess in grp for r in sess if r["mode"] == m]
                ok = sum(r["read"] and r["us"] <= B * 1000.0 for r in rs)
                entry[m] = {"ok": ok, "n": len(rs), "pct": round(100.0 * ok / len(rs), 1)}
            entry["par_minus_orig_L10"] = block_diff_ci(grp, "par", "side", B, 10, rng)
            if "early" in modes:
                entry["early_minus_orig_L10"] = block_diff_ci(grp, "early", "side", B, 10, rng)
            out[grp_key][lbl] = entry

    for cid in P3_IDS:
        out["P3_per_session"][cid] = {}
        for B in (39.98, 50.0, 66.7, 80.0, 120.0):
            lbl = f"{B:.2f}"
            entry = {}
            for m in ("side", "par", "early"):
                rs = [r for r in clip_elig[cid] if r["mode"] == m]
                ok = sum(r["read"] and r["us"] <= B * 1000.0 for r in rs)
                entry[m] = {"ok": ok, "n": len(rs), "pct": round(100.0 * ok / len(rs), 1)}
            out["P3_per_session"][cid][lbl] = entry
    return out


def session_reads(clip_elig):
    """In-frame reads at 39.98 ms per session and schedule: [reads, eligible frames]."""
    out = {}
    for cid, rows in clip_elig.items():
        out[cid] = {}
        for m in ("side", "ego", "rect", "par", "early"):
            rs = [r for r in rows if r["mode"] == m]
            if rs:
                out[cid][m] = [sum(r["read"] and r["us"] <= BUDGET_US for r in rs), len(rs)]
    return out


def print_report(res):
    print("=== 0. IN-FRAME READS PER SESSION (B = 39.98 ms; side = orig, ego = adapted EgoQR, rect = seq) ===")
    for cid, d in res["session_reads"].items():
        print(f"  {cid:15s} " + "  ".join(f"{m} {k}/{n} ({100.0 * k / n:.1f}%)" for m, (k, n) in d.items()))
    print()
    print("=== 1. P2 TIMING SESSION (qr_live36.txt) ===")
    for k, v in res["p2_timing"].items():
        print(f"  {k}: total={v['total']}, loc={v['located']}, elig={v['eligible']}, "
              f"pfail={v['prefix_failed']}, early_R_over_B={v['early_trailing_R_over_B_raw_pct']}% (raw) / "
              f"{v['early_trailing_R_over_B_oh_pct']}% (+overheads)")
        print(f"    elig medians (ms):  {v['medians_elig_ms']}")
        print(f"    pfail medians (ms): {v['medians_pfail_ms']}")

    print("\n=== 2. PROCESSING INTERVALS & SKIPPED FRAMES ===")
    iv = res["intervals"]
    print(f"  P2+P3 in-window:    {iv['p2_p3_in_window']}")
    print(f"  P1+P2+P3 in-window: {iv['p1_p2_p3_in_window']}")
    print("  After schedule:")
    for m, v in iv["after_schedule"].items():
        print(f"    {m:6s}: {v}")
    print(f"  All frames after <=39.98ms:  {iv['all_frames_after_in_budget']}")
    print(f"  All frames after > 39.98ms:  {iv['all_frames_after_over_budget']}")
    print(f"  Eligible   after <=39.98ms:  {iv['eligible_after_in_budget']}")
    print(f"  Eligible   after > 39.98ms:  {iv['eligible_after_over_budget']}")

    print("\n=== 3. BLOCK-RESAMPLED 95% CIs (B = 39.98 ms) ===")
    for k, v in res["block_cis"]["pooled"].items():
        s = " | ".join(f"{L}:[{d['lo']:+.1f},{d['hi']:+.1f}]" for L, d in v.items())
        d0 = v["L10"]
        print(f"  {k:22s} ({d0['a_ok']}/{d0['a_n']} vs {d0['b_ok']}/{d0['b_n']}, {d0['diff_pp']:+5.1f}pp): {s}")
    print("  Per-session par - orig:")
    for cid, v in res["block_cis"]["per_session_par_vs_orig"].items():
        d0 = v["L10"]
        s = " | ".join(f"{L}:[{d['lo']:+.1f},{d['hi']:+.1f}]" for L, d in v.items())
        print(f"    {cid:15s} ({d0['diff_pp']:+5.1f}pp): {s}")
    print("  12-session Delta bootstrap:")
    for L, d in res["delta_boot"].items():
        print(f"    {L}: excl_par={d['excl_par']}, excl_early={d['excl_early']}, spans_zero={d['spans_zero']}")
        for cid, sd in d["sessions"].items():
            if sd["sign"] != "span0":
                print(f"      {cid:15s}: [{sd['lo']:+.1f}, {sd['hi']:+.1f}] ({sd['sign']})")

    print("\n=== 4. MULTI-BUDGET PREFIX SEPARATION (P3, early - par) ===")
    mb = res["multibudget"]
    for s in P3_IDS:
        print(f"  {s}:")
        for B in BUDGETS:
            c = mb["cells"][s][str(B)]
            f = c["full"]["L10"]
            p10 = c["pfail"]["L10"]
            p20 = c["pfail"]["L20"]
            print(f"    B={B:5.2f} (P2={c['p2_pred']}, IN={c['in_pred']}) | "
                  f"FULL {f['diff_pp']:+5.1f} L10[{f['lo']:+5.1f},{f['hi']:+5.1f}] | "
                  f"PFAIL {p10['a_ok']:3d}/{p10['a_n']:3d} vs {p10['b_ok']:3d}/{p10['b_n']:3d} "
                  f"{p10['diff_pp']:+5.1f} L10[{p10['lo']:+5.1f},{p10['hi']:+5.1f}] L20[{p20['lo']:+5.1f},{p20['hi']:+5.1f}]")
    print("  20-cell policy summary:")
    for kind, d in mb["policy_summary"].items():
        print(f"    [{kind}] {d}")
    print("  Sliding window:")
    for w, d in mb["sliding_window"].items():
        print(f"    {w}: {d}")

    print("\n=== 5. INDIRECT TTFR ESTIMATES (B = 39.98 ms) ===")
    for cid, d in res["ttfr"].items():
        parts = []
        for md in ("side", "par", "early"):
            if md in d["schedules"]:
                sd = d["schedules"][md]
                parts.append(
                    f"{md}: p={sd['read_rate_pct']:4.1f}% geom={sd['geom_ttfr_ms']}ms "
                    f"emp_med={sd['emp_med_ttfr_ms']}ms emp_p90={sd['emp_p90_ttfr_ms']}ms "
                    f"(cens={sd['censored_tail_frames']})"
                )
        print(f"  {cid:15s} (med_dt={d['med_dt_ms']:5.1f}ms): " + " | ".join(parts))

    print("\n=== 6. RELAXED-DEADLINE SENSITIVITY (39.98..120 ms & inf) ===")
    for grp_key in ("P1_P2_pooled", "P3_pooled"):
        print(f"  {grp_key}:")
        for lbl, entry in res["deadline_sensitivity"][grp_key].items():
            rates = "  ".join(
                f"{m}={entry[m]['ok']}/{entry[m]['n']}({entry[m]['pct']:4.1f}%)"
                for m in ("side", "ego", "rect", "par", "early") if m in entry
            )
            cp = entry["par_minus_orig_L10"]
            extra = f" | par-orig {cp['diff_pp']:+5.1f} [{cp['lo']:+5.1f},{cp['hi']:+5.1f}]"
            if "early_minus_orig_L10" in entry:
                ce = entry["early_minus_orig_L10"]
                extra += f" | early-orig {ce['diff_pp']:+5.1f} [{ce['lo']:+5.1f},{ce['hi']:+5.1f}]"
            print(f"    B={lbl:6s}: {rates}{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--live-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "logs" / "live_sessions",
        help="Directory with the qr_live*.txt session logs.",
    )
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    clip_all, clip_elig = load_all_clips(args.live_dir)
    res = {
        "session_reads": session_reads(clip_elig),
        "p2_timing": analyze_p2_timing(args.live_dir),
        "intervals": analyze_intervals(clip_all, args.live_dir),
        "block_cis": analyze_block_cis(clip_elig),
        "delta_boot": analyze_delta_block_boot(clip_elig),
        "multibudget": analyze_multibudget_and_window(clip_elig),
        "ttfr": analyze_ttfr(clip_all, clip_elig),
        "deadline_sensitivity": analyze_deadline_sensitivity(clip_elig),
    }
    print_report(res)
    if args.json_out:
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
