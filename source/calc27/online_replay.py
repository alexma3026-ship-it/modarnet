"""P1-4: Retrospective causal online sliding-window scheduling replay on P3 logs.

Evaluates a runnable online sliding-window controller using rejection-sampling
replay on the interleaved P3 live-preview streams (par / early alternating
frame-by-frame in calc16/results/live/qr_live37.txt):
  - Fixed overheads (O0, H) are calibrated strictly on P1/P2 seq frames (same as
    calc26/criterion.py), with zero P3 calibration leakage.
  - At every decision point after warm-up, parameters q and per-frame step time
    pools are estimated strictly from the preceding W eligible (par + early)
    frames (causal, zero look-ahead).
  - The criterion picks 'par' if r_hat_par - r_hat_early > 0.02, 'early' if
    r_hat_early - r_hat_par > 0.02, and falls back to 'early' on ties (<= 2 pp).
  - Rejection-sampling scoring: a subsequent frame is scored iff its actually
    executed schedule equals the controller's chosen schedule.

Compares window sizes W in {16, 20, 30, 40} across all 5 frame budgets
B in {25.0, 33.3, 39.98, 50.0, 66.7} ms (20 cells) against:
  - always-early
  - always-par
  - static P2 cross-batch forecast (runnable tie -> early)
  - in-sample timing model (runnable tie -> early)
  - per-cell oracle max(r_par, r_early)

Writes calc27/results/online_replay.md and calc27/results/online_replay.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "calc16"))
sys.path.insert(0, str(REPO / "calc26"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import criterion as cr  # noqa: E402
from live_budget import CLIPS  # noqa: E402

P3_NAMES = ("043 糊图", "044 版本 2", "045 纸、暗", "046 开灯")
EN_NAMES = {
    "043 糊图": "Defocus",
    "044 版本 2": "Version 2",
    "045 纸、暗": "Paper, dim",
    "046 开灯": "Lit room",
}
BUDGETS = (25.0, 33.3, 39.98, 50.0, 66.7)
WINDOWS = (16, 20, 30, 40)
MC_DRAWS = 8000


def eval_window_decision(hist_rows, B, rng):
    """Estimate (q, time_pool) strictly from hist_rows and pick runnable order."""
    has_par = any(r["mode"] == "par" for r in hist_rows)
    has_early = any(r["mode"] == "early" for r in hist_rows)
    if not has_par or not has_early:
        return "early", 0.0, 0.0, "warmup"

    p = cr.estimate(hist_rows)
    # Use a local RNG for reproducibility and speed
    saved_rng, saved_m = cr.RNG, cr.M
    cr.RNG, cr.M = rng, MC_DRAWS
    try:
        pool = cr.time_pool(hist_rows)
        t = cr.sample_times(pool, 1.0)
        r_par = cr.expected_rate("par", p, t, B, forecast=False)
        r_early = cr.expected_rate("early", p, t, B, forecast=False)
    finally:
        cr.RNG, cr.M = saved_rng, saved_m

    raw = cr.pick(r_par, r_early)
    chosen = "par" if raw == "par" else "early"
    return chosen, r_par, r_early, raw


def replay_session(rows, B, W, stride=None, cold_start="early", seed=42):
    """Causal sliding-window rejection-sampling replay on one session's chronological
    par/early eligible frames.

    Updates decision every `stride` frames (default: W // 2, i.e., periodic window
    update; pass stride=1 for per-frame sliding window) using the last W frames.
    During warm-up (i < W), runs `cold_start`.
    """
    if stride is None:
        stride = max(1, W // 2)
    rng = np.random.default_rng(seed)

    # Full-session & post-warmup metrics
    full_hits, full_n = 0, 0
    post_hits, post_n = 0, 0
    par_chosen, early_chosen = 0, 0
    post_par_chosen, post_early_chosen = 0, 0
    switches = 0
    prev_chosen = None
    chosen = cold_start

    for i, r in enumerate(rows):
        if i >= W and (i == W or (i - W) % stride == 0):
            hist = rows[i - W:i]
            chosen, _, _, _ = eval_window_decision(hist, B, rng)
        elif i < W:
            chosen = cold_start

        if prev_chosen is not None and chosen != prev_chosen:
            switches += 1
        prev_chosen = chosen

        if chosen == "par":
            par_chosen += 1
            if i >= W:
                post_par_chosen += 1
        else:
            early_chosen += 1
            if i >= W:
                post_early_chosen += 1

        if r["mode"] == chosen:
            ok = int(r["read"] and (r["us"] / 1000.0 <= B))
            full_hits += ok
            full_n += 1
            if i >= W:
                post_hits += ok
                post_n += 1

    # Post-warmup baselines on the exact same tail rows[W:]
    tail = rows[W:]
    p_h, p_n = cr.measured(tail, "par", B)
    e_h, e_n = cr.measured(tail, "early", B)
    # Full-session baselines
    fp_h, fp_n = cr.measured(rows, "par", B)
    fe_h, fe_n = cr.measured(rows, "early", B)

    return {
        "n_total": len(rows),
        "full_hits": full_hits,
        "full_n": full_n,
        "full_rate": full_hits / full_n if full_n else 0.0,
        "post_hits": post_hits,
        "post_n": post_n,
        "post_rate": post_hits / post_n if post_n else 0.0,
        "full_par": fp_h / fp_n if fp_n else 0.0,
        "full_early": fe_h / fe_n if fe_n else 0.0,
        "post_par": p_h / p_n if p_n else 0.0,
        "post_early": e_h / e_n if e_n else 0.0,
        "par_frac": par_chosen / len(rows) if rows else 0.0,
        "post_par_frac": post_par_chosen / len(tail) if tail else 0.0,
        "switches": switches,
    }


def main():
    # Load all clips to calibrate fixed overheads O0, H identically to calc26 (P1/P2 seq only)
    all_data = {c[0]: cr.load(c) for c in CLIPS}
    cr.O0, cr.H, n_g, n_b = cr.calibrate_overhead([all_data[c[0]] for c in CLIPS])
    print(f"Calibrated fixed overheads from P1/P2 seq: O0={cr.O0:.2f} ms ({n_g}), H={cr.H:.2f} ms ({n_b})")

    # Load existing static P2 forecast & in-sample labels from calc27/results/budget.json
    budget_cells = json.loads((ROOT / "results" / "budget.json").read_text(encoding="utf-8"))
    bmap = {(c["clip"], round(float(c["B"]), 2)): c for c in budget_cells}

    # Filter P3 rows strictly to par/early in chronological order
    p3_rows = {name: [r for r in all_data[name] if r["mode"] in ("par", "early")] for name in P3_NAMES}
    for name, rows in p3_rows.items():
        n_p = sum(r["mode"] == "par" for r in rows)
        n_e = sum(r["mode"] == "early" for r in rows)
        print(f"  {name} ({EN_NAMES[name]}): {len(rows)} eligible par/early frames (par={n_p}, early={n_e})")

    results = {
        "overhead_ms": {"O0": round(cr.O0, 4), "H": round(cr.H, 4)},
        "windows": {},
        "concat_stream": {},
    }

    for W in WINDOWS:
        per_cell = []
        for name in P3_NAMES:
            rows = p3_rows[name]
            for B in BUDGETS:
                res = replay_session(rows, B, W, stride=max(1, W // 2), cold_start="early", seed=100 + W)
                bc = bmap[(name, round(B, 2))]
                fc_order = "par" if bc["fc_pick"] == "par" else "early"
                in_order = "par" if bc["in_pick"] == "par" else "early"

                full_best = max(res["full_par"], res["full_early"])
                post_best = max(res["post_par"], res["post_early"])
                fc_rate = res["full_par"] if fc_order == "par" else res["full_early"]
                in_rate = res["full_par"] if in_order == "par" else res["full_early"]

                per_cell.append({
                    "clip": name,
                    "scene": EN_NAMES[name],
                    "B": B,
                    "W": W,
                    **res,
                    "fc_order": fc_order,
                    "in_order": in_order,
                    "loss_online_full_pp": 100.0 * (full_best - res["full_rate"]),
                    "loss_online_post_pp": 100.0 * (post_best - res["post_rate"]),
                    "loss_early_full_pp": 100.0 * (full_best - res["full_early"]),
                    "loss_early_post_pp": 100.0 * (post_best - res["post_early"]),
                    "loss_par_full_pp": 100.0 * (full_best - res["full_par"]),
                    "loss_fc_full_pp": 100.0 * (full_best - fc_rate),
                    "loss_insample_full_pp": 100.0 * (full_best - in_rate),
                })

        def agg(cells, key):
            vals = [c[key] for c in cells]
            return round(float(np.mean(vals)), 2), round(float(np.max(vals)), 2)

        b39 = [c for c in per_cell if abs(c["B"] - 39.98) < 0.01]
        b50 = [c for c in per_cell if abs(c["B"] - 50.0) < 0.01]
        tight = [c for c in per_cell if c["B"] <= 33.4]

        results["windows"][str(W)] = {
            "W": W,
            "all20_mean_max": {
                "online_full": agg(per_cell, "loss_online_full_pp"),
                "online_post": agg(per_cell, "loss_online_post_pp"),
                "always_early_full": agg(per_cell, "loss_early_full_pp"),
                "always_early_post": agg(per_cell, "loss_early_post_pp"),
                "always_par_full": agg(per_cell, "loss_par_full_pp"),
                "static_p2_full": agg(per_cell, "loss_fc_full_pp"),
                "insample_full": agg(per_cell, "loss_insample_full_pp"),
            },
            "b39_98_mean_max": {
                "online_full": agg(b39, "loss_online_full_pp"),
                "always_early_full": agg(b39, "loss_early_full_pp"),
                "static_p2_full": agg(b39, "loss_fc_full_pp"),
            },
            "b50_mean_max": {
                "online_full": agg(b50, "loss_online_full_pp"),
                "always_early_full": agg(b50, "loss_early_full_pp"),
                "static_p2_full": agg(b50, "loss_fc_full_pp"),
            },
            "tight_mean_max": {
                "online_full": agg(tight, "loss_online_full_pp"),
                "always_early_full": agg(tight, "loss_early_full_pp"),
                "static_p2_full": agg(tight, "loss_fc_full_pp"),
            },
            "cells": per_cell,
        }

    # Concatenated multi-scene stream (Defocus -> Version 2 -> Paper, dim -> Lit room)
    concat_rows = []
    for name in P3_NAMES:
        concat_rows.extend(p3_rows[name])
    for B in (39.98, 50.0):
        results["concat_stream"][str(B)] = {}
        for W in WINDOWS:
            res = replay_session(concat_rows, B, W, stride=max(1, W // 2), cold_start="early", seed=200 + W)
            results["concat_stream"][str(B)][str(W)] = res

    (ROOT / "results" / "online_replay.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Render concise Markdown report
    lines = [
        "# P1-4: Online Sliding-Window Rejection-Sampling Replay on P3 Logs",
        "",
        "Causal replay on interleaved P3 `par`/`early` frames (`qr_live37.txt`). "
        "Overheads calibrated strictly on P1/P2 `seq` frames (`O0=%.2f ms, H=%.2f ms`). "
        "Decision updated every `W/2` eligible frames using only the preceding `W` frames; "
        "ties (`<= 2 pp`) and warm-up (`i < W`) fall back to `early`. "
        "Loss `L = max(r_par, r_early) - r_policy` in percentage points (pp)." % (cr.O0, cr.H),
        "",
        "## 1. Equal-Weighted Mean / Max Loss L (pp) Across All 20 Cells (4 P3 Scenes x 5 Budgets)",
        "",
        "| Window W | Online SW (full) | Online SW (post-warmup) | Static P2 Forecast | Always-early (full) | Always-par (full) | In-sample Model |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for W in WINDOWS:
        m = results["windows"][str(W)]["all20_mean_max"]
        lines.append(
            f"| W={W} | {m['online_full'][0]:.2f} / {m['online_full'][1]:.1f} | "
            f"{m['online_post'][0]:.2f} / {m['online_post'][1]:.1f} | "
            f"{m['static_p2_full'][0]:.2f} / {m['static_p2_full'][1]:.1f} | "
            f"{m['always_early_full'][0]:.2f} / {m['always_early_full'][1]:.1f} | "
            f"{m['always_par_full'][0]:.2f} / {m['always_par_full'][1]:.1f} | "
            f"{m['insample_full'][0]:.2f} / {m['insample_full'][1]:.1f} |"
        )

    lines += [
        "",
        "## 2. Breakdown by Budget Slice (Full-Session Mean / Max Loss L, pp)",
        "",
        "| Window W | B=39.98 ms (Online / Early / P2) | B=50 ms flip (Online / Early / P2) | Tight <=33.3 ms (Online / Early / P2) |",
        "| --- | --- | --- | --- |",
    ]
    for W in WINDOWS:
        w = results["windows"][str(W)]
        b39, b50, tg = w["b39_98_mean_max"], w["b50_mean_max"], w["tight_mean_max"]
        lines.append(
            f"| W={W} | {b39['online_full'][0]:.2f} / {b39['always_early_full'][0]:.2f} / {b39['static_p2_full'][0]:.2f} | "
            f"{b50['online_full'][0]:.2f} / {b50['always_early_full'][0]:.2f} / {b50['static_p2_full'][0]:.2f} | "
            f"{tg['online_full'][0]:.2f} / {tg['always_early_full'][0]:.2f} / {tg['static_p2_full'][0]:.2f} |"
        )

    # Detailed 20-cell table for W=30 (typical 15-frame-per-arm window)
    lines += [
        "",
        "## 3. Per-Cell Detail for W=30 (Full-Session Rejection-Sampling Replay)",
        "",
        "| Scene | B (ms) | par | early | Online SW | %par chosen | L(Online) | L(P2) | L(Early) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in results["windows"]["30"]["cells"]:
        lines.append(
            f"| {c['scene']} | {c['B']:g} | {100*c['full_par']:.1f}% | {100*c['full_early']:.1f}% | "
            f"{100*c['full_rate']:.1f}% ({c['full_hits']}/{c['full_n']}) | {100*c['par_frac']:.0f}% | "
            f"{c['loss_online_full_pp']:.1f} | {c['loss_fc_full_pp']:.1f} | {c['loss_early_full_pp']:.1f} |"
        )

    lines += [
        "",
        "## 4. Concatenated 4-Scene Stream (Total 768 Eligible par/early Frames)",
        "",
        "| Budget B | W | Online SW | Always-early | Always-par | %par chosen | Switches |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for B in (39.98, 50.0):
        for W in WINDOWS:
            r = results["concat_stream"][str(B)][str(W)]
            lines.append(
                f"| {B} ms | W={W} | {100*r['full_rate']:.1f}% ({r['full_hits']}/{r['full_n']}) | "
                f"{100*r['full_early']:.1f}% | {100*r['full_par']:.1f}% | "
                f"{100*r['par_frac']:.0f}% | {r['switches']} |"
            )

    md = "\n".join(lines) + "\n"
    (ROOT / "results" / "online_replay.md").write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
