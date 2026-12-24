"""Table 5 BarBeR multi-seed ONNX export, RKNN 1.5 INT8 quantization,
RK3568 on-board NPU (600 MHz) batch inference, zxingcpp 2.3.0 scoring,
and n=3 statistical aggregation + 12 paired comparisons.

Subcommands:
  export-quant  (run in WSL2 /root/espcn-train/bin/python): fuse & export 16 ONNX,
                quantize all 16 via /root/rknn15-venv using fixed calc25/onnx/calib_f{0..3}.txt
  board-score   (run in Windows Python 3.13 with C:\py\calc15 zxingcpp): push each .rknn
                to RK3568 via hdc, pin NPU 600 MHz, run batch_sr on fold{0..3}.u8, decode
                with zxingcpp 2.3.0, and write calc28/results/multiseed_t5.md + append CSV.
"""
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CALC25 = REPO / "calc25"
BARBER_DIR = HERE / "barber"
CKPT_DIR = BARBER_DIR / "ckpt"
ONNX_DIR = BARBER_DIR / "onnx"
OUT_DIR = BARBER_DIR / "outputs"
BOARD_DIR = BARBER_DIR / "board_results"
RESULTS = HERE / "results"

NETS = ("ours", "ecbsr_M4C16")
FOLDS = (0, 1, 2, 3)
NEW_SEEDS = (1, 2)
ALL_SEEDS = (0, 1, 2)
FOLD_NAMES = ("A", "B", "C", "D")
HDC = r"C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe"
REMOTE_BOARD = "/data/local/tmp/rknn/calc28_barber"
RKNN_PY = "/root/rknn15-venv/bin/python"


def tag_of(net, seed, fold):
    return f"{net}_s{seed}_f{fold}"


def cmd_export_quant(partial=False):
    """Run inside WSL2 /root/espcn-train/bin/python."""
    sys.path[:0] = [
        str(REPO / "calc25"),
        str(REPO / "calc17"),
        str(REPO / "calc20"),
        str(REPO / "calc16"),
        str(REPO / "qr_research" / "ext" / "mosaic-sr"),
        str(REPO / "qr_research" / "ext" / "mosaic-sr" / "3rd-party"),
    ]
    import torch
    from models_qr import build_train, deploy

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    for seed in NEW_SEEDS:
        for net in NETS:
            for fold in FOLDS:
                tag = tag_of(net, seed, fold)
                ckpt = CKPT_DIR / f"{net}_s{seed}_barber{fold}_last.pt"
                if not ckpt.is_file():
                    if partial:
                        continue
                    raise FileNotFoundError(ckpt)
                onnx_path = ONNX_DIR / f"{tag}.onnx"
                rknn_path = ONNX_DIR / f"{tag}.rknn"
                calib_txt = CALC25 / "onnx" / f"calib_f{fold}.txt"

                if not onnx_path.is_file():
                    model, _, _, _, _ = build_train(net)
                    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
                    assert int(blob["step"]) >= 24000, f"Incomplete ckpt: {ckpt} step={blob['step']}"
                    model.load_state_dict(blob["model"])
                    model = deploy(net, model)
                    x = torch.rand(1, 1, 128, 128)
                    with torch.no_grad():
                        ref = model(x)
                    torch.onnx.export(
                        model, x, str(onnx_path),
                        input_names=["input"], output_names=["output"],
                        opset_version=12, dynamo=False,
                    )
                    print(f"[export] {tag} -> {onnx_path.name} out={tuple(ref.shape)}", flush=True)
                else:
                    print(f"[export] {tag} cached", flush=True)

                if not rknn_path.is_file():
                    cmd = [
                        RKNN_PY, "-u", str(CALC25 / "build_rknn.py"),
                        str(onnx_path), str(rknn_path), str(calib_txt),
                    ]
                    subprocess.run(cmd, check=True)
                    print(f"[quant]  {tag} -> {rknn_path.name} ({rknn_path.stat().st_size} B)", flush=True)
                else:
                    print(f"[quant]  {tag} cached", flush=True)
    print("=== ALL 16 BARBER ONNX + RKNN EXPORTS DONE ===", flush=True)


def run_hdc(*args):
    proc = subprocess.run([HDC, *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"hdc {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout


def pin_npu_600mhz():
    script = (
        "for d in /sys/class/devfreq/*; do "
        "base=$(basename \"$d\"); name=$(cat \"$d/name\" 2>/dev/null || true); "
        "echo \"$base $name\" | grep -qi npu || echo \"$base $name\" | grep -q fde40000 || continue; "
        "if grep -q 600000000 \"$d/available_frequencies\"; then "
        "echo userspace > \"$d/governor\" 2>/dev/null || true; "
        "echo 600000000 > \"$d/min_freq\"; echo 600000000 > \"$d/max_freq\"; "
        "echo SET $(cat \"$d/cur_freq\"); "
        "else echo AVAIL $(cat \"$d/available_frequencies\"); fi; break; done"
    )
    out = run_hdc("shell", script)
    print("[board] npu:", " ".join(out.split()), flush=True)


def board_infer_and_score_one(net, seed, fold, count):
    sys.path.insert(0, r"C:\py\calc15")
    import zxingcpp

    tag = tag_of(net, seed, fold)
    done_json = BOARD_DIR / f"{tag}.json"
    if done_json.is_file():
        row = json.loads(done_json.read_text(encoding="utf-8"))
        print(f"[board] {tag} cached: {row['zxing']}/{row['count']} ({row['median_us']/1000:.2f} ms)", flush=True)
        return row

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    BOARD_DIR.mkdir(parents=True, exist_ok=True)
    local_out = OUT_DIR / f"{tag}.u8"
    local_times = OUT_DIR / f"{tag}.times"
    summary_txt = OUT_DIR / f"{tag}.txt"

    if not (local_out.is_file() and local_times.is_file() and summary_txt.is_file()):
        remote_in = f"{REMOTE_BOARD}/fold{fold}.u8"
        remote_out = f"{REMOTE_BOARD}/out.u8"
        remote_times = f"{REMOTE_BOARD}/times.bin"
        run_hdc("file", "send", str(ONNX_DIR / f"{tag}.rknn"), f"{REMOTE_BOARD}/model.rknn")
        ld = "/data/local/tmp/rknn/rknn-pack/lib/ld-linux-aarch64.so.1"
        lib = "/data/local/tmp/rknn/rknn-pack/lib"
        cmd = (f"{ld} --library-path {lib} {REMOTE_BOARD}/batch_sr "
               f"{REMOTE_BOARD}/model.rknn {remote_in} {count} {remote_out} {remote_times}")
        t0 = time.time()
        text = run_hdc("shell", cmd)
        run_hdc("file", "recv", remote_out, str(local_out))
        run_hdc("file", "recv", remote_times, str(local_times))
        run_hdc("shell", f"rm -f {REMOTE_BOARD}/model.rknn {remote_out} {remote_times}")
        summary_txt.write_text(text, encoding="utf-8")
        print(f"[board] {tag} inferred {count} crops in {time.time()-t0:.1f}s | {text.strip()}", flush=True)

    raw = np.fromfile(local_out, dtype=np.uint8)
    side = int(round((raw.size / count) ** 0.5))
    images = raw.reshape(count, side, side)
    fmt = zxingcpp.BarcodeFormat.QRCode
    hits = 0
    for image in images:
        for code in zxingcpp.read_barcodes(np.ascontiguousarray(image), formats=fmt, return_errors=True):
            if code.valid and code.text:
                hits += 1
                break
    times = np.fromfile(local_times, dtype=np.int64)
    row = {
        "net": net,
        "seed": seed,
        "fold": fold,
        "count": int(count),
        "zxing": int(hits),
        "median_us": int(np.median(times)) if len(times) else None,
        "p90_us": int(np.percentile(times, 90)) if len(times) else None,
        "board": summary_txt.read_text(encoding="utf-8").strip(),
    }
    done_json.write_text(json.dumps(row, indent=1), encoding="utf-8")
    print(f"[score] {tag}: {hits}/{count} ({100*hits/count:.2f}%) | "
          f"med={row['median_us']/1000:.2f} ms, P90={row['p90_us']/1000:.2f} ms", flush=True)
    return row


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO), text=True
        ).strip()
    except Exception:
        return "unknown"


def mean_std(vals):
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def cmd_board_score(partial=False):
    targets = run_hdc("list", "targets").strip()
    if not targets or targets == "[Empty]":
        raise SystemExit("No RK3568 device connected via hdc")
    print("[board] target:", targets.splitlines()[0], flush=True)

    run_hdc("shell", f"mkdir -p {REMOTE_BOARD}")
    run_hdc("file", "send", str(CALC25 / "batch_sr"), f"{REMOTE_BOARD}/batch_sr")
    run_hdc("shell", f"chmod 755 {REMOTE_BOARD}/batch_sr")
    pin_npu_600mhz()

    # Upload each fold's input once per fold (avoids re-sending 33 MB x 4 times)
    counts = {}
    for fold in FOLDS:
        meta = json.loads((CALC25 / "inputs" / f"fold{fold}.json").read_text(encoding="utf-8"))
        counts[fold] = int(meta["count"])
        run_hdc("file", "send", str(CALC25 / "inputs" / f"fold{fold}.u8"), f"{REMOTE_BOARD}/fold{fold}.u8")

    # Run all ready (net, seed, fold) combinations
    for fold in FOLDS:
        for seed in NEW_SEEDS:
            for net in NETS:
                tag = tag_of(net, seed, fold)
                if not (ONNX_DIR / f"{tag}.rknn").is_file():
                    if partial:
                        continue
                    raise FileNotFoundError(ONNX_DIR / f"{tag}.rknn")
                board_infer_and_score_one(net, seed, fold, counts[fold])

    if partial:
        print("=== PARTIAL BOARD INFERENCE & SCORING DONE ===", flush=True)
        return

    # Clean up remote board inputs
    run_hdc("shell", f"rm -rf {REMOTE_BOARD}")

    # Load all 24 results (seeds 0, 1, 2 x 2 nets x 4 folds)
    data = {}
    for net in NETS:
        for fold in FOLDS:
            # seed 0 from calc25/results/board/
            s0 = json.loads((CALC25 / "results" / "board" / f"{net}_f{fold}.json").read_text(encoding="utf-8"))
            data[(net, 0, fold)] = s0
            for seed in NEW_SEEDS:
                data[(net, seed, fold)] = json.loads((BOARD_DIR / f"{tag_of(net, seed, fold)}.json").read_text(encoding="utf-8"))

    # Aggregate statistics
    commit = git_commit()
    t5_csv_rows = []
    summary = {"models": {}, "paired_diffs": []}

    for net in NETS:
        fold_stats = {}
        totals = []
        meds, p90s = [], []
        for seed in ALL_SEEDS:
            tot = 0
            for fold in FOLDS:
                r = data[(net, seed, fold)]
                tot += r["zxing"]
                meds.append(r["median_us"] / 1000.0)
                p90s.append(r["p90_us"] / 1000.0)
                ckpt_rel = (f"calc25/ckpt/{net}_barber{fold}_last.pt" if seed == 0
                            else f"calc28/barber/ckpt/{net}_s{seed}_barber{fold}_last.pt")
                t5_csv_rows.append({
                    "table": "Table5",
                    "config": net,
                    "seed": seed,
                    "fold": FOLD_NAMES[fold],
                    "precision": "INT8_board",
                    "syn541": "",
                    "heldout365": "",
                    "testrect68": "",
                    "barber_reads": r["zxing"],
                    "checkpoint_path": ckpt_rel,
                    "code_commit": commit,
                })
            totals.append(tot)
        for fold in FOLDS:
            vals = [data[(net, s, fold)]["zxing"] for s in ALL_SEEDS]
            m, sd = mean_std(vals)
            fold_stats[FOLD_NAMES[fold]] = {"per_seed": vals, "mean": round(m, 2), "std": round(sd, 2)}
        tm, tsd = mean_std(totals)
        summary["models"][net] = {
            "folds": fold_stats,
            "total": {"per_seed": totals, "mean": round(tm, 2), "std": round(tsd, 2)},
            "npu_median_ms_range": [round(min(meds), 2), round(max(meds), 2)],
            "npu_p90_ms_range": [round(min(p90s), 2), round(max(p90s), 2)],
        }

    # 12 paired comparisons: same fold, same seed (ModARNet - ECBSR-M4C16)
    pos_count = 0
    for fold in FOLDS:
        for seed in ALL_SEEDS:
            d = data[("ours", seed, fold)]["zxing"] - data[("ecbsr_M4C16", seed, fold)]["zxing"]
            if d > 0:
                pos_count += 1
            summary["paired_diffs"].append({
                "fold": FOLD_NAMES[fold], "seed": seed,
                "ours": data[("ours", seed, fold)]["zxing"],
                "ecbsr_M4C16": data[("ecbsr_M4C16", seed, fold)]["zxing"],
                "diff": d,
            })
    seed_total_diffs = [
        summary["models"]["ours"]["total"]["per_seed"][i]
        - summary["models"]["ecbsr_M4C16"]["total"]["per_seed"][i]
        for i in range(len(ALL_SEEDS))
    ]
    dm, dsd = mean_std(seed_total_diffs)
    summary["paired_summary"] = {
        "positive_out_of_12": pos_count,
        "per_seed_total_diff": seed_total_diffs,
        "total_diff_mean": round(dm, 2),
        "total_diff_std": round(dsd, 2),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "multiseed_t5.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Merge into unified multiseed_runs.csv (preserve Table4 rows, replace any old Table5 rows)
    csv_path = RESULTS / "multiseed_runs.csv"
    fieldnames = [
        "table", "config", "seed", "fold", "precision",
        "syn541", "heldout365", "testrect68", "barber_reads",
        "checkpoint_path", "code_commit",
    ]
    existing = []
    if csv_path.is_file():
        with open(csv_path, encoding="utf-8") as f:
            existing = [r for r in csv.DictReader(f) if r["table"] != "Table5"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(existing + t5_csv_rows)

    # Render Markdown summary
    lines = [
        "# Table 5 BarBeR 4-Fold Multi-Seed On-Board INT8 Summary (n = 3, seeds 0, 1, 2)",
        "",
        "| Model | Fold A (1,988) | Fold B (1,925) | Fold C (2,121) | Fold D (2,128) | 4-Fold Total (8,162) | NPU med / P90 (ms) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for net, disp in (("ecbsr_M4C16", "ECBSR-M4C16"), ("ours", "ModARNet (ours)")):
        ms = summary["models"][net]
        fs = [f"{ms['folds'][fn]['mean']:.1f} ± {ms['folds'][fn]['std']:.1f}" for fn in FOLD_NAMES]
        tot = f"{ms['total']['mean']:.1f} ± {ms['total']['std']:.1f}"
        mr = ms["npu_median_ms_range"]
        pr = ms["npu_p90_ms_range"]
        lines.append(f"| {disp} | {' | '.join(fs)} | {tot} | {mr[0]:.2f}--{mr[1]:.2f} / {pr[0]:.2f}--{pr[1]:.2f} |")

    lines += [
        "",
        "## Per-Seed 4-Fold Totals & Paired Comparisons (ModARNet - ECBSR-M4C16)",
        f"- ModARNet totals (seeds 0, 1, 2): `{summary['models']['ours']['total']['per_seed']}`",
        f"- ECBSR-M4C16 totals (seeds 0, 1, 2): `{summary['models']['ecbsr_M4C16']['total']['per_seed']}`",
        f"- Paired total diffs (seeds 0, 1, 2): `{seed_total_diffs}` (mean ± std = **{dm:.1f} ± {dsd:.1f}**)",
        f"- Fold-by-seed paired wins: **{pos_count} / 12** positive",
        "",
        "| Fold | Seed 0 (ours / ecbsr / diff) | Seed 1 (ours / ecbsr / diff) | Seed 2 (ours / ecbsr / diff) |",
        "| --- | --- | --- | --- |",
    ]
    for fn in FOLD_NAMES:
        cells = []
        for s in ALL_SEEDS:
            p = next(x for x in summary["paired_diffs"] if x["fold"] == fn and x["seed"] == s)
            cells.append(f"{p['ours']} / {p['ecbsr_M4C16']} ({p['diff']:+d})")
        lines.append(f"| Fold {fn} | {' | '.join(cells)} |")

    md = "\n".join(lines) + "\n"
    (RESULTS / "multiseed_t5.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    partial = "--partial" in sys.argv[2:]
    if cmd == "export-quant":
        cmd_export_quant(partial=partial)
    elif cmd == "board-score":
        cmd_board_score(partial=partial)
    else:
        raise SystemExit(f"Unknown subcommand: {cmd}")
