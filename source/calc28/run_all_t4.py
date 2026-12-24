"""End-to-end Table 4 multi-seed pipeline inside WSL2.

Runs 2 parallel batches of 3 trainings (4 threads each on 12-core CPU),
exports ONNX, runs RKNN 1.5 INT8 simulation with fixed calib_1.txt,
evaluates all 10 new entries, and writes multiseed_runs.csv + multiseed_t4.md.
"""
import subprocess
import sys
import time
from pathlib import Path

PY = "/root/espcn-train/bin/python"
RKNN_PY = "/root/rknn15-venv/bin/python"
CWD = "/mnt/d/project/papers/bigpaper/calc16"
SCRIPT = "/mnt/d/project/papers/bigpaper/calc28/multiseed_t4.py"
RKNN_SIM = "/mnt/d/project/papers/bigpaper/calc16/rknn_sim.py"
LOG_DIR = Path("/mnt/d/project/papers/bigpaper/calc28/results/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def run_parallel_batch(jobs, batch_name):
    print(f"=== Starting {batch_name}: {jobs} ===", flush=True)
    t0 = time.time()
    procs = []
    for cfg, seed in jobs:
        lf = LOG_DIR / f"{cfg}_s{seed}.log"
        f = open(lf, "w", encoding="utf-8")
        cmd = [PY, "-u", SCRIPT, "train", cfg, "--seed", str(seed), "--steps", "3000", "--threads", "4"]
        print(f"  spawn {cfg} s{seed} -> {lf.name}", flush=True)
        p = subprocess.Popen(cmd, cwd=CWD, stdout=f, stderr=subprocess.STDOUT)
        procs.append((cfg, seed, p, f, lf))
    failed = []
    for cfg, seed, p, f, lf in procs:
        rc = p.wait()
        f.close()
        print(f"  done  {cfg} s{seed}: rc={rc} ({round(time.time() - t0)}s elapsed)", flush=True)
        if rc != 0:
            failed.append((cfg, seed, rc, lf))
    if failed:
        raise RuntimeError(f"{batch_name} had failures: {failed}")
    print(f"=== Finished {batch_name} in {round(time.time() - t0)}s ===", flush=True)


def run_step(cmd, name):
    print(f"=== {name} ===", flush=True)
    t0 = time.time()
    subprocess.run(cmd, cwd=CWD, check=True)
    print(f"=== {name} done in {round(time.time() - t0)}s ===", flush=True)


def main():
    t_all = time.time()
    run_parallel_batch([
        ("ours_l1_nocond_gain", 1),
        ("ours_l1_gray_gain", 1),
        ("ours_l1_single112", 1),
    ], "Batch 1 (seed=1)")

    run_parallel_batch([
        ("ours_l1_nocond_gain", 2),
        ("ours_l1_gray_gain", 2),
        ("ours_l1_single112", 2),
    ], "Batch 2 (seed=2)")

    run_step([PY, "-u", SCRIPT, "export"], "Export ONNX (4 gain models)")
    run_step([
        RKNN_PY, "-u", RKNN_SIM,
        "ours_l1_nocond_gain_s1", "ours_l1_nocond_gain_s2",
        "ours_l1_gray_gain_s1", "ours_l1_gray_gain_s2",
    ], "RKNN 1.5 INT8 simulation (fixed calib_1.txt)")
    run_step([PY, "-u", SCRIPT, "eval"], "Evaluate all 10 new Table 4 entries")
    run_step([PY, "-u", SCRIPT, "summarize"], "Summarize n=3 mean +/- std & CSV")
    print(f"=== ALL TABLE 4 MULTI-SEED PIPELINE COMPLETED in {round(time.time() - t_all)}s ===", flush=True)


if __name__ == "__main__":
    main()
