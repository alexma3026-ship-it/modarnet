"""Table 4 multi-seed ablation runner (seeds 1 and 2, combined with existing seed 0).

Reuses calc16/calc24 codepaths so data, hyper-parameters, calibration set
(calc16/onnx/calib_1.txt), and evaluation match the original seed=0 runs exactly.

Usage (inside WSL2 /root/espcn-train/bin/python, cwd=/mnt/d/project/papers/bigpaper/calc16):
    python ../calc28/multiseed_t4.py train <config> --seed 1 --threads 4
    python ../calc28/multiseed_t4.py export
    python ../calc28/multiseed_t4.py eval
    python ../calc28/multiseed_t4.py summarize
"""
import argparse
import csv
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CALC16 = REPO / "calc16"
CALC24 = REPO / "calc24"
sys.path.insert(0, str(REPO / "calc15"))
sys.path.insert(0, str(CALC16))
sys.path.insert(0, str(CALC24))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import run24  # noqa: E402 (applies WSL path hooks and SingleScaleModARNet/GrayQRSet)
import nets  # noqa: E402
import qrdata  # noqa: E402
import slot  # noqa: E402
import table1  # noqa: E402
import train_sr  # noqa: E402
import export_onnx  # noqa: E402

RESULTS = HERE / "results"
RESULTS.mkdir(parents=True, exist_ok=True)

# Base Table 4 configs to replicate with seeds 1 and 2 (seed 0 already exists)
CONFIGS = {
    "ours_l1_nocond_gain": {
        "label": "Deployed (binary + aug)",
        "net": "ours_l1_nocond",
        "gain": 0.5,
        "gray": False,
        "do_int8": True,
        "seed0_fp32": "ours_l1_nocond_gain",
        "seed0_int8": "ours_l1_nocond_gain_int8",
        "seed0_ckpt": "calc16/ckpt/ours_l1_nocond_gain_hard.pt",
    },
    "ours_l1_gray_gain": {
        "label": "Dual-scale, cont. gray + aug",
        "net": "ours_l1_gray",
        "gain": 0.5,
        "gray": True,
        "do_int8": True,
        "seed0_fp32": "ours_l1_gray_gain",
        "seed0_int8": "ours_l1_gray_gain_int8",
        "seed0_ckpt": "calc16/ckpt/ours_l1_gray_gain_hard.pt",
    },
    "ours_l1_single112": {
        "label": "Single-scale (c=47, 113k)",
        "net": "ours_l1_single112",
        "gain": 0.0,
        "gray": False,
        "do_int8": False,
        "seed0_fp32": "ours_l1_single112",
        "seed0_int8": None,
        "seed0_ckpt": "calc16/ckpt/ours_l1_single112_hard.pt",
    },
}

NEW_SEEDS = (1, 2)
EXTRA_SEEDS = {"ours_l1_single112": (3,)}


def entry_name(cfg_key, seed):
    return f"{cfg_key}_s{seed}"


def tag_name(cfg_key, seed):
    return f"{cfg_key}_s{seed}_hard"


def register_entries():
    for cfg_key, meta in CONFIGS.items():
        for s in NEW_SEEDS + EXTRA_SEEDS.get(cfg_key, ()):
            e = entry_name(cfg_key, s)
            t = tag_name(cfg_key, s)
            table1.ENTRIES[e] = (meta["net"], t)


register_entries()


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO), text=True
        ).strip()
    except Exception:
        return "unknown"


def train_seed(cfg_key, seed, steps=3000, threads=4):
    meta = CONFIGS[cfg_key]
    net_name = meta["net"]
    gain = meta["gain"]
    tag = tag_name(cfg_key, seed)
    ckpt_path = train_sr.CKPT / (tag + ".pt")
    log_path = RESULTS / (tag + "_train.json")
    if ckpt_path.is_file() and log_path.is_file():
        print(f"[{tag}] already trained, skipping", flush=True)
        return

    torch.set_num_threads(threads)
    rng = random.Random(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

    model = nets.build(net_name)
    train_p, deploy_p = run24.count_params(model)
    print(f"[{tag}] net={net_name} seed={seed} gain={gain} threads={threads} "
          f"train_p={train_p} deploy_p={deploy_p}", flush=True)

    ds = run24.GrayQRSet("hard", gain=gain) if meta["gray"] else qrdata.QRSet("hard", gain=gain)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))

    train_sr.CKPT.mkdir(parents=True, exist_ok=True)
    gen = train_sr.batches(ds, rng)
    best = (-1, 1e9)
    log = []
    t0 = time.time()
    run_loss = 0.0
    for step in range(1, steps + 1):
        model.train()
        lr, hr, cen, bits, side = next(gen)
        per = train_sr.loss_ours("ours_l1", model, lr, hr, cen, bits, side, rng)
        loss = per.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run_loss += loss.item()
        if step % train_sr.EVAL == 0 or step == steps:
            model.eval()
            score = slot.quick_eval(net_name, model, tag)
            rec = {"step": step, "loss": round(run_loss / train_sr.EVAL, 5),
                   "sec": round(time.time() - t0), **score}
            log.append(rec)
            print(f"[{tag}] " + json.dumps(rec), flush=True)
            picked = score["v003"] + score["synth"]
            key = (picked, -run_loss)
            if key[0] > best[0] or (key[0] == best[0] and -key[1] < best[1]):
                best = (key[0], -key[1])
                torch.save(model.state_dict(), ckpt_path)
            run_loss = 0.0

    log_path.write_text(json.dumps({
        "config": cfg_key, "entry": entry_name(cfg_key, seed), "net": net_name,
        "tag": tag, "seed": seed, "steps": steps, "gain": gain,
        "train_params": train_p, "deploy_params": deploy_p,
        "best": best[0], "log": log,
    }, indent=2), encoding="utf-8")
    print(f"[{tag}] finished in {round(time.time() - t0)}s, best={best[0]}", flush=True)


def export_all():
    entries = []
    for cfg_key, meta in CONFIGS.items():
        if meta["do_int8"]:
            for s in NEW_SEEDS:
                entries.append(entry_name(cfg_key, s))
    run24.export_entries(entries)


def run_entry_nowx(entry):
    """Evaluate FP32 or simulated INT8 entry on real + synthetic + pure-C rect (no WeChat)."""
    out_file = table1.OUT / (entry + ".json")
    if entry.endswith("_int8"):
        _model, fn = None, table1.int8_fn(entry[:-5])
    else:
        _model, fn = table1.load_entry(entry)
    if fn is None:
        print(entry, "no weights, skipped", flush=True)
        return None
    rows = table1.evalkit.score(entry, fn, wechat=False)
    synth = table1.synth_scores(entry, fn, None)
    result = table1.add_rect({"entry": entry, "rows": rows, "synth": synth})
    table1.OUT.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result), encoding="utf-8")
    return result


def eval_all():
    entries = []
    for cfg_key, meta in CONFIGS.items():
        for s in NEW_SEEDS + EXTRA_SEEDS.get(cfg_key, ()):
            e = entry_name(cfg_key, s)
            entries.append(e)
            if meta["do_int8"]:
                entries.append(e + "_int8")
    for e in entries:
        out_file = table1.OUT / (e + ".json")
        if out_file.is_file():
            print(f"[eval] {e} cached, re-using {out_file.name}", flush=True)
            continue
        res = run_entry_nowx(e)
        if res:
            print("[eval] " + table1.summary_line(res), flush=True)


def mean_std(vals):
    m = statistics.mean(vals)
    sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd


def summarize():
    commit = git_commit()
    csv_rows = []
    summary = {}

    for cfg_key, meta in CONFIGS.items():
        precs = [("FP32", False)]
        if meta["do_int8"]:
            precs.append(("INT8", True))

        all_seeds = (0,) + NEW_SEEDS + EXTRA_SEEDS.get(cfg_key, ())
        for prec_label, is_int8 in precs:
            group_key = f"{cfg_key}_{prec_label.lower()}"
            per_seed = []
            for s in all_seeds:
                if s == 0:
                    e = meta["seed0_int8"] if is_int8 else meta["seed0_fp32"]
                    ckpt = meta["seed0_ckpt"]
                else:
                    e = entry_name(cfg_key, s) + ("_int8" if is_int8 else "")
                    ckpt = f"calc16/ckpt/{tag_name(cfg_key, s)}.pt"
                st = run24.heldout_stats(e)
                if st is None:
                    continue
                row = {
                    "table": "Table4",
                    "config": cfg_key,
                    "seed": s,
                    "fold": "",
                    "precision": prec_label,
                    "syn541": st["synth541_zx"],
                    "heldout365": st["heldout365_zx"],
                    "testrect68": st["v002_rect"],
                    "barber_reads": "",
                    "checkpoint_path": ckpt,
                    "code_commit": commit,
                }
                csv_rows.append(row)
                per_seed.append(row)

            # Separate converged seeds (syn541 > 0) for reporting; keep all seeds in CSV
            converged = [r for r in per_seed if r["syn541"] > 0]
            non_conv = [r["seed"] for r in per_seed if r["syn541"] == 0]
            use = converged if len(converged) >= 2 else per_seed
            syn_m, syn_s = mean_std([r["syn541"] for r in use])
            ho_m, ho_s = mean_std([r["heldout365"] for r in use])
            tr_m, tr_s = mean_std([r["testrect68"] for r in use])
            summary[group_key] = {
                "label": meta["label"],
                "config": cfg_key,
                "precision": prec_label,
                "n": len(use),
                "non_converged_seeds": non_conv,
                "runs": per_seed,
                "syn541": {"mean": round(syn_m, 2), "std": round(syn_s, 2)},
                "heldout365": {"mean": round(ho_m, 2), "std": round(ho_s, 2)},
                "testrect68": {"mean": round(tr_m, 2), "std": round(tr_s, 2)},
            }

    csv_path = RESULTS / "multiseed_runs.csv"
    fieldnames = [
        "table", "config", "seed", "fold", "precision",
        "syn541", "heldout365", "testrect68", "barber_reads",
        "checkpoint_path", "code_commit",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(csv_rows)

    # Paired PTQ drops per seed for binary vs continuous gray
    bin_drops, gray_drops = [], []
    for s in (0,) + NEW_SEEDS:
        bf = next(r for r in csv_rows if r["config"] == "ours_l1_nocond_gain" and r["precision"] == "FP32" and r["seed"] == s)
        bi = next(r for r in csv_rows if r["config"] == "ours_l1_nocond_gain" and r["precision"] == "INT8" and r["seed"] == s)
        gf = next(r for r in csv_rows if r["config"] == "ours_l1_gray_gain" and r["precision"] == "FP32" and r["seed"] == s)
        gi = next(r for r in csv_rows if r["config"] == "ours_l1_gray_gain" and r["precision"] == "INT8" and r["seed"] == s)
        bin_drops.append(bf["syn541"] - bi["syn541"])
        gray_drops.append(gf["syn541"] - gi["syn541"])

    bd_m, bd_s = mean_std(bin_drops)
    gd_m, gd_s = mean_std(gray_drops)
    paired_diff = [g - b for g, b in zip(gray_drops, bin_drops)]
    summary["ptq_drop_comparison"] = {
        "binary_fp32_minus_int8": {"per_seed": bin_drops, "mean": round(bd_m, 2), "std": round(bd_s, 2)},
        "gray_fp32_minus_int8": {"per_seed": gray_drops, "mean": round(gd_m, 2), "std": round(gd_s, 2)},
        "gray_minus_binary_drop": paired_diff,
    }

    (RESULTS / "multiseed_t4.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Table 4 Multi-Seed Ablation Summary (n = 3, seeds 0, 1, 2)",
        "",
        "| Variant | Prec. | Syn. (541) | Held-out (365) | Test rect. (68) | Per-seed Syn. (541) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    order = [
        "ours_l1_single112_fp32",
        "ours_l1_gray_gain_fp32",
        "ours_l1_gray_gain_int8",
        "ours_l1_nocond_gain_fp32",
        "ours_l1_nocond_gain_int8",
    ]
    for k in order:
        g = summary[k]
        seeds_str = ", ".join(str(r["syn541"]) for r in g["runs"])
        lines.append(
            f"| {g['label']} | {g['precision']} | "
            f"{g['syn541']['mean']:.1f} ± {g['syn541']['std']:.1f} | "
            f"{g['heldout365']['mean']:.1f} ± {g['heldout365']['std']:.1f} | "
            f"{g['testrect68']['mean']:.1f} ± {g['testrect68']['std']:.1f} | "
            f"{seeds_str} |"
        )
    lines += [
        "",
        "## PTQ Drop (FP32 - INT8 on Syn. 541, paired by seed)",
        f"- Binary supervision (`ours_l1_nocond_gain`): per-seed {bin_drops}, mean ± std = **{bd_m:.1f} ± {bd_s:.1f}**",
        f"- Continuous gray (`ours_l1_gray_gain`): per-seed {gray_drops}, mean ± std = **{gd_m:.1f} ± {gd_s:.1f}**",
        f"- Paired difference (gray drop - binary drop): {paired_diff}",
        "",
        f"CSV written to `{csv_path}`.",
    ]
    md = "\n".join(lines) + "\n"
    (RESULTS / "multiseed_t4.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("train")
    pt.add_argument("config", choices=list(CONFIGS.keys()))
    pt.add_argument("--seed", type=int, required=True)
    pt.add_argument("--steps", type=int, default=3000)
    pt.add_argument("--threads", type=int, default=4)

    sub.add_parser("export")
    sub.add_parser("eval")
    sub.add_parser("summarize")
    args = ap.parse_args()

    if args.cmd == "train":
        train_seed(args.config, args.seed, steps=args.steps, threads=args.threads)
    elif args.cmd == "export":
        export_all()
    elif args.cmd == "eval":
        eval_all()
    elif args.cmd == "summarize":
        summarize()


if __name__ == "__main__":
    main()
