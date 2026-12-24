"""Standalone GPU trainer for BarBeR 4-fold multi-seed (ModARNet & ECBSR-M4C16).

Matches calc17/train_barber.py and calc25/train_qr.py identically:
  - 24,000 steps (120 epochs x 200 steps), batch 16, last checkpoint kept
  - gain = 0.0, no test-fold checkpoint selection
  - ModARNet (ours): c=32, cm=48, cond=False, Adam lr=1e-3, cosine decay, L1 loss
  - ECBSR-M4C16: M=4, C=16, with_idt=False, prelu, scale=2, colors=1,
                 Adam lr=5e-4 constant, L1 loss
  - Full seed control: random, numpy, torch, cuda, DataLoader generator & workers
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "pydeps"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from barber_data import BarberTrain  # noqa: E402
from ECBSR.ecbsr import ECBSR  # noqa: E402

STEPS = 24000
BATCH = 16
EPOCH = 200


class RepConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.k3 = nn.Conv2d(cin, cout, 3, padding=1)
        self.k1 = nn.Conv2d(cin, cout, 1)
        self.idt = cin == cout
        self.fused = None

    def forward(self, x):
        if self.fused is not None:
            return self.fused(x)
        y = self.k3(x) + self.k1(x)
        return y + x if self.idt else y


class ModARNet(nn.Module):
    def __init__(self, c=32, cm=48):
        super().__init__()
        self.cond = False
        self.context = True
        self.stem = nn.Sequential(RepConv(1, c), nn.ReLU(inplace=True))
        self.down = nn.Sequential(nn.Conv2d(c, cm, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.mid = nn.Sequential(*[nn.Sequential(RepConv(cm, cm), nn.ReLU(inplace=True))
                                   for _ in range(3)])
        self.up = nn.Sequential(nn.Conv2d(cm, 4 * c, 1), nn.PixelShuffle(2))
        self.body = nn.Sequential(*[nn.Sequential(RepConv(c, c), nn.ReLU(inplace=True))
                                    for _ in range(2)])
        self.head = nn.Sequential(RepConv(c, 4), nn.PixelShuffle(2))
        self.logits = False

    def forward(self, x):
        s = self.stem(x)
        s = s + self.up(self.mid(self.down(s)))
        logit = self.head(self.body(s))
        return logit if self.logits else torch.sigmoid(logit)


def build_model(net):
    if net == "ours":
        model = ModARNet(c=32, cm=48)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda step: 0.5 * (1 + math.cos(math.pi * min(step, STEPS) / STEPS)))
        return model, opt, sched, "step"
    if net == "ecbsr_M4C16":
        model = ECBSR(module_nums=4, channel_nums=16, with_idt=False,
                      act_type="prelu", scale=2, colors=1)
        opt = torch.optim.Adam(model.parameters(), lr=5e-4)
        sched = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=120)
        return model, opt, sched, "epoch"
    raise ValueError(f"Unknown net: {net}")


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    import cv2
    cv2.setNumThreads(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net", choices=("ours", "ecbsr_M4C16"))
    ap.add_argument("--fold", type=int, required=True, choices=(0, 1, 2, 3))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=STEPS)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = HERE / "ckpt"
    log_dir = HERE / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{args.net}_s{args.seed}_f{args.fold}"
    ckpt_path = ckpt_dir / f"{args.net}_s{args.seed}_barber{args.fold}_last.pt"
    log_path = log_dir / f"{tag}.json"

    model, opt, sched, when = build_model(args.net)
    model.to(device)
    step = 0
    history = []
    if ckpt_path.is_file():
        blob = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(blob["model"])
        opt.load_state_dict(blob["opt"])
        sched.load_state_dict(blob["sched"])
        step = int(blob["step"])
        if log_path.is_file():
            history = json.loads(log_path.read_text(encoding="utf-8")).get("log", [])
        if step >= args.steps:
            print(f"[{tag}] already done at step {step}", flush=True)
            return
        print(f"[{tag}] resume from step {step}", flush=True)

    data_path = HERE / "data" / f"fold{args.fold}_train.npz"
    ds = BarberTrain(path=data_path, gain=0.0)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    loader = DataLoader(
        ds, batch_size=BATCH, shuffle=True, num_workers=args.workers,
        drop_last=True, persistent_workers=args.workers > 0, pin_memory=True,
        generator=gen, worker_init_fn=seed_worker,
    )
    print(f"[{tag}] device={device} crops={len(ds)} params={sum(p.numel() for p in model.parameters())} "
          f"start_step={step}", flush=True)

    model.train()
    running = 0.0
    seen = 0
    t0 = time.time()
    checked_batch = False
    while step < args.steps:
        for ld, hd in loader:
            if not checked_batch:
                assert float(ld.std()) > 0.05 and float(hd.std()) > 0.05, (
                    f"Degenerate batch! ld std={float(ld.std()):.4f}, hd std={float(hd.std()):.4f}"
                )
                checked_batch = True
            step += 1
            ld = ld.to(device, non_blocking=True)
            hd = hd.to(device, non_blocking=True)
            out = model(ld)
            loss = (out - hd).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if when == "step":
                sched.step()
            running += float(loss.item())
            seen += 1
            if step % EPOCH == 0 or step == args.steps:
                if when == "epoch":
                    sched.step()
                entry = {"step": step, "loss": round(running / max(seen, 1), 6),
                         "sec": round(time.time() - t0)}
                history.append(entry)
                if step == EPOCH or step % 2000 == 0 or step == args.steps:
                    print(f"[{tag}] {json.dumps(entry)}", flush=True)
                if step % 4000 == 0 or step == args.steps:
                    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    torch.save({
                        "model": cpu_state, "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "step": step,
                        "net": args.net, "seed": args.seed, "gain": 0.0, "fold": args.fold,
                    }, ckpt_path)
                    log_path.write_text(json.dumps({
                        "net": args.net, "fold": args.fold, "seed": args.seed,
                        "gain": 0.0, "steps": args.steps, "loss": "l1", "log": history,
                    }, indent=1), encoding="utf-8")
                running = 0.0
                seen = 0
            if step >= args.steps:
                break
    print(f"[{tag}] DONE in {round(time.time() - t0)}s", flush=True)


if __name__ == "__main__":
    main()
