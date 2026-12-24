"""Train one BarBeR QR fold. Checkpoints and logs stay in calc25.

Same budget as calc17: 24000 steps, batch 16, last epoch kept.
The test fold is not used to pick weights.
"""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CALC17 = ROOT.parent / "calc17"
sys.path[:0] = [r"C:\py\calc15", str(CALC17), str(ROOT.parent / "calc16")]

import torch
from torch.utils.data import DataLoader

import train_barber as tb  # noqa: E402
from barber_data import BarberTrain  # noqa: E402
from common import NEW_NETS, train_npz  # noqa: E402
from models_qr import build_train, loss_of  # noqa: E402

CKPT = ROOT / "ckpt"
LOGS = ROOT / "results" / "train"


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: train_qr.py NET FOLD")
    net = sys.argv[1]
    fold = int(sys.argv[2])
    if net not in NEW_NETS:
        raise SystemExit("this queue trains the 2024-2026 set: %s" % net)
    if fold not in (0, 1, 2, 3):
        raise SystemExit("fold must be 0, 1, 2 or 3")
    tb.stay_awake()
    torch.set_num_threads(6)
    random.seed(0)
    torch.manual_seed(0)
    CKPT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    model, opt, sched, kind, when = build_train(net)
    path = CKPT / ("%s_barber%d_last.pt" % (net, fold))
    log_path = LOGS / ("%s_f%d.json" % (net, fold))
    step = 0
    history = []
    if path.is_file():
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        sched.load_state_dict(blob["sched"])
        step = int(blob["step"])
        if log_path.is_file():
            history = json.loads(log_path.read_text(encoding="utf-8")).get("log", [])
        print("resume", net, "fold", fold, step, flush=True)
    if step >= tb.STEPS:
        print("done", net, fold, step, flush=True)
        return
    data_path = train_npz(fold)
    if not data_path.is_file():
        raise SystemExit("missing %s" % data_path)
    ds = BarberTrain(path=data_path, gain=0.0)
    generator = torch.Generator()
    generator.manual_seed(0)
    loader = DataLoader(ds, batch_size=tb.BATCH, shuffle=True, num_workers=4,
                        drop_last=True, persistent_workers=True,
                        generator=generator, worker_init_fn=tb.seed_worker)
    print("train", net, "fold", fold, "crops", len(ds), "from", step, "params",
          sum(p.numel() for p in model.parameters()), flush=True)
    model.train()
    running = 0.0
    seen = 0
    t0 = time.time()
    while step < tb.STEPS:
        for ld, hd in loader:
            step += 1
            out = model(ld)
            loss = loss_of(kind, out, hd)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if when == "step":
                sched.step()
            running += float(loss.item())
            seen += 1
            if step % tb.EPOCH == 0 or step == tb.STEPS:
                if when == "epoch":
                    sched.step()
                entry = {"step": step, "loss": running / max(seen, 1),
                         "sec": round(time.time() - t0)}
                history.append(entry)
                print(json.dumps(entry), flush=True)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "step": step, "net": net,
                            "seed": 0, "gain": 0.0, "fold": fold}, path)
                log_path.write_text(json.dumps(
                    {"net": net, "fold": fold, "seed": 0, "gain": 0.0,
                     "steps": tb.STEPS, "loss": kind, "log": history},
                    indent=1), encoding="utf-8")
                running = 0.0
                seen = 0
            if step >= tb.STEPS:
                break
    print("done", net, fold, step, flush=True)


if __name__ == "__main__":
    main()
