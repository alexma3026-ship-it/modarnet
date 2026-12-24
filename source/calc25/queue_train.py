"""Train the 2024-2026 networks on BarBeR folds 0-3, one run at a time.

Resumes a finished checkpoint instead of starting over. Logs go to
results/queue.log.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import ALL_FOLDS, NEW_NETS  # noqa: E402

NETS = NEW_NETS
FOLDS = ALL_FOLDS


def main():
    log_path = ROOT / "results" / "queue.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for net in NETS:
        for fold in FOLDS:
            line = "start %s fold %d\n" % (net, fold)
            print(line, end="", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(line)
            proc = subprocess.run(
                [sys.executable, "-u", str(ROOT / "train_qr.py"), net, str(fold)],
                cwd=str(ROOT))
            done = "exit %s fold %d code %d\n" % (net, fold, proc.returncode)
            print(done, end="", flush=True)
            with log_path.open("a", encoding="utf-8") as log:
                log.write(done)
            if proc.returncode != 0:
                raise SystemExit(proc.returncode)
    print("queue done", flush=True)


if __name__ == "__main__":
    main()
