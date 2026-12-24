"""Concurrent GPU queue runner for all 16 BarBeR multi-seed trainings on RTX 4060 Ti."""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
TRAIN = str(HERE / "train_barber_gpu.py")
LOG_DIR = HERE / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# 16 jobs: 2 models x 4 folds x 2 seeds
JOBS = [
    (net, fold, seed)
    for seed in (1, 2)
    for net in ("ours", "ecbsr_M4C16")
    for fold in (0, 1, 2, 3)
]
MAX_CONCURRENT = 4


def main():
    t0 = time.time()
    pending = list(JOBS)
    running = []
    done = 0
    failed = []

    print(f"=== Starting 16 BarBeR GPU trainings (concurrency={MAX_CONCURRENT}) ===", flush=True)
    while pending or running:
        while pending and len(running) < MAX_CONCURRENT:
            net, fold, seed = pending.pop(0)
            tag = f"{net}_s{seed}_f{fold}"
            lf = LOG_DIR / f"{tag}.out"
            f = open(lf, "w", encoding="utf-8")
            cmd = [PY, "-u", TRAIN, net, "--fold", str(fold), "--seed", str(seed), "--workers", "4"]
            print(f"[{round(time.time()-t0):5d}s] SPAWN {tag}", flush=True)
            p = subprocess.Popen(cmd, cwd=str(HERE), stdout=f, stderr=subprocess.STDOUT)
            running.append((tag, p, f, lf, time.time()))

        still = []
        for tag, p, f, lf, ts in running:
            rc = p.poll()
            if rc is None:
                still.append((tag, p, f, lf, ts))
            else:
                f.close()
                done += 1
                print(f"[{round(time.time()-t0):5d}s] DONE  {tag} rc={rc} ({round(time.time()-ts)}s) [{done}/16]", flush=True)
                if rc != 0:
                    failed.append((tag, rc, str(lf)))
        running = still
        if running:
            time.sleep(3)

    if failed:
        print("FAILED JOBS:", failed, flush=True)
        sys.exit(1)
    print(f"=== ALL 16 BARBER GPU TRAININGS COMPLETED in {round(time.time()-t0)}s ===", flush=True)


if __name__ == "__main__":
    main()
