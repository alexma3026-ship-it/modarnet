"""Train a network on the BarBeR fold-0 QR crops.

Budget matches the Mosaic-SR training script: 120 epochs of 200 steps,
batch 16, 24000 steps. The last epoch is kept. A checkpoint every epoch
can be resumed. The test fold is not used to pick weights.

Names: ours, ours_small (c=16, cm=24), ours_nocontext (no half-resolution
path), ours_ecb and ours_small_ecb (RepConv replaced by RepECB; fused
deployment is still one 3x3), ecbsr_M4C8, ecbsr_M4C16, espcn. --seed and
--gain change the checkpoint name so seed 0 without gain stays
ours_barber0_last.pt.
"""
import argparse
import ctypes
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
MOSAIC = ROOT.parent / "qr_research" / "ext" / "mosaic-sr"
sys.path[:0] = [str(ROOT), str(ROOT.parent / "calc16"), str(MOSAIC), str(MOSAIC / "3rd-party")]

import nets  # noqa: E402
from barber_data import BarberTrain  # noqa: E402

CKPT = ROOT / "ckpt"
LOGS = ROOT / "results" / "train"
STEPS = 24000
BATCH = 16
EPOCH = 200


ARCHS = ("ours", "ours_small", "ours_nocontext", "ours_ecb", "ours_small_ecb",
         "ecbsr_M4C8", "ecbsr_M4C16", "espcn")


def arch_of(name):
    """ours_gain_s2 -> ours. The suffix is the run, not the architecture."""
    name = re.sub(r"_s\d+$", "", name)
    if name.endswith("_gain"):
        name = name[: -len("_gain")]
    return name


def run_tag(net, seed, gain):
    tag = net
    if gain:
        tag += "_gain"
    if seed:
        tag += "_s%d" % seed
    return tag


def build(name):
    arch = arch_of(name)
    if arch == "ours":
        model = nets.ModARNet(c=32, cm=48, cond=False)
        return _adam_cosine(model, "l1")
    if arch == "ours_small":
        model = nets.ModARNet(c=16, cm=24, cond=False)
        return _adam_cosine(model, "l1")
    if arch == "ours_nocontext":
        model = nets.ModARNet(c=32, cm=48, cond=False, context=False)
        return _adam_cosine(model, "l1")
    if arch == "ours_ecb":
        model = nets.ModARNet(c=32, cm=48, cond=False, block="ecb")
        return _adam_cosine(model, "l1")
    if arch == "ours_small_ecb":
        model = nets.ModARNet(c=16, cm=24, cond=False, block="ecb")
        return _adam_cosine(model, "l1")
    if arch in ("ecbsr_M4C8", "ecbsr_M4C16"):
        from ECBSR.ecbsr import ECBSR
        channels = 16 if arch.endswith("C16") else 8
        model = ECBSR(module_nums=4, channel_nums=channels, with_idt=False,
                      act_type="prelu", scale=2, colors=1)
        opt = torch.optim.Adam(model.parameters(), lr=5e-4)
        sched = torch.optim.lr_scheduler.ConstantLR(opt, factor=1.0, total_iters=120)
        return model, opt, sched, "l1", "epoch"
    if arch == "espcn":
        from ESPCN.model import ESPCN
        model = ESPCN()
        opt = torch.optim.Adam([
            {"params": model.conv1.parameters(), "lr": 1e-2},
            {"params": model.conv2.parameters(), "lr": 1e-2},
            {"params": model.conv3.parameters(), "lr": 1e-3},
        ])
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.01 ** (1 / 119))
        return model, opt, sched, "mse", "epoch"
    raise SystemExit("unknown net %s" % name)


def _adam_cosine(model, kind):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: 0.5 * (1 + math.cos(math.pi * min(step, STEPS) / STEPS)))
    return model, opt, sched, kind, "step"


def loss_of(kind, out, hd):
    if isinstance(out, (list, tuple)):
        out = out[-1]
    if kind == "l1":
        return (out - hd).abs().mean()
    return ((out - hd) ** 2).mean()


def stay_awake():
    # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: keep the machine awake while this runs.
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000002)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    import numpy as np
    np.random.seed(worker_seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net", choices=list(ARCHS))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gain", type=float, default=0.0)
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()
    stay_awake()
    torch.set_num_threads(6)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    CKPT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    tag = run_tag(args.net, args.seed, args.gain > 0)
    model, opt, sched, kind, when = build(args.net)
    path = CKPT / ("%s_barber%d_last.pt" % (tag, args.fold))
    log_name = tag if args.fold == 0 else "%s_f%d" % (tag, args.fold)
    log_path = LOGS / ("%s.json" % log_name)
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
        print("resume", step, flush=True)
    ds = BarberTrain(path=ROOT / "data" / ("fold%d_train.npz" % args.fold), gain=args.gain)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=args.workers,
                        drop_last=True, persistent_workers=args.workers > 0,
                        generator=generator, worker_init_fn=seed_worker)
    print("train", tag, "crops", len(ds), "from", step, "params",
          sum(p.numel() for p in model.parameters()), flush=True)
    model.train()
    running = 0.0
    seen = 0
    t0 = time.time()
    while step < args.steps:
        for ld, hd in loader:
            step += 1
            out = model(ld)
            loss = loss_of(kind, out, hd)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if when == "step":
                sched.step()
            running += loss.item()
            seen += 1
            if step % EPOCH == 0 or step == args.steps:
                if when == "epoch":
                    sched.step()
                entry = {"step": step, "loss": running / max(seen, 1), "sec": round(time.time() - t0)}
                history.append(entry)
                print(json.dumps(entry), flush=True)
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                            "sched": sched.state_dict(), "step": step, "net": tag,
                            "seed": args.seed, "gain": args.gain}, path)
                log_path.write_text(json.dumps(
                    {"net": tag, "arch": args.net, "seed": args.seed, "gain": args.gain,
                     "steps": args.steps, "loss": kind, "log": history},
                    indent=1), encoding="utf-8")
                running = 0.0
                seen = 0
            if step >= args.steps:
                break
    print("done", tag, step, flush=True)


if __name__ == "__main__":
    main()
