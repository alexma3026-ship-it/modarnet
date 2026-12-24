"""Train one network of table 1 (or table 3) on one generated set.

Usage: python train_sr.py NET [--data hard] [--steps 3000] [--tag NAME] [--ohem]

Same budget for every net: Adam, cosine decay, batch 16, 64x64 input patches
(full 128 crops for the module classifier). Loss is L1 on the 256 target,
except where the method defines its own: Tanaka, module-centre weighted MSE;
the module classifier, cross-entropy at module centres; Mosaic-SR, the sum
over its three steps. Every EVAL steps the weights are scored by zxing on the
003 frames (grid-fail ones) and 200 synthetic hard test crops; the best are kept.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import nets  # noqa: E402
import slot  # noqa: E402
from qrdata import QRSet  # noqa: E402

CKPT = ROOT / "ckpt"
LOGS = ROOT / "results" / "train"
LR0 = {"edsr": 2e-4, "imdn_rtc": 5e-4, "lenet": 5e-4, "ecbsr": 5e-4, "qrcnn": 5e-4,
       "tanaka": 5e-4}
EVAL = 500
BATCH = 16
PATCH = 64


def center_mask(cen, size):
    """Disks of a quarter module radius at every module centre (Tanaka)."""
    b = cen.shape[0]
    yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    pitch = (cen[:, 0, -1, 0] - cen[:, 0, 0, 0]).abs() / (cen.shape[2] - 1)
    r = (pitch / 4).clamp(min=1.0)
    mask = torch.zeros(b, size, size)
    for i in range(b):
        c = cen[i].reshape(-1, 2)
        d = (xx[None] - c[:, 0, None, None]) ** 2 + (yy[None] - c[:, 1, None, None]) ** 2
        mask[i] = (d <= r[i] ** 2).any(0).float()
    return mask.unsqueeze(1)


def sample_at(logit, cen, size):
    """Values of a 1-channel map at pixel coordinates cen (B,21,21,2)."""
    g = (cen + 0.5) / size * 2 - 1
    return F.grid_sample(logit, g, mode="bilinear", align_corners=False)[:, 0]


def batches(ds, rng):
    idx = list(range(len(ds)))
    while True:
        rng.shuffle(idx)
        for s in range(0, len(idx) - BATCH + 1, BATCH):
            items = [ds[i] for i in idx[s:s + BATCH]]
            yield [torch.stack([it[k] for it in items]) for k in range(len(items[0]))]


def crop_patch(lr, hr, mask, rng, offset=False):
    y = rng.randrange(0, 128 - PATCH + 1)
    x = rng.randrange(0, 128 - PATCH + 1)
    lr = lr[:, :, y:y + PATCH, x:x + PATCH]
    hr = hr[:, :, 2 * y:2 * y + 2 * PATCH, 2 * x:2 * x + 2 * PATCH]
    if mask is not None:
        mask = mask[:, :, 2 * y:2 * y + 2 * PATCH, 2 * x:2 * x + 2 * PATCH]
    if offset:
        return lr, hr, mask, (2 * x, 2 * y)
    return lr, hr, mask


def cond_plane(lr, side):
    return torch.cat([lr, (side / 256.0).view(-1, 1, 1, 1).expand_as(lr)], 1)


def loss_ours(name, model, lr, hr, cen, bits, side, rng):
    """L1 on sigmoid output, plus cross-entropy of the logit at true module
    centres (skipped for the _l1 ablation). The logit is for white, like the
    image, so the module label is 1 - dark."""
    x = cond_plane(lr, side) if model.cond else lr
    x, hr, _m, (ox, oy) = crop_patch(x, hr, None, rng, offset=True)
    model.logits = True
    logit = model(x)
    model.logits = False
    per = (torch.sigmoid(logit) - hr).abs().mean((1, 2, 3))
    if "_l1" not in name:
        c = cen - torch.tensor([ox, oy], dtype=cen.dtype)
        size = 2 * PATCH
        valid = ((c[..., 0] >= 0) & (c[..., 0] <= size - 1) &
                 (c[..., 1] >= 0) & (c[..., 1] <= size - 1)).float()
        v = sample_at(logit, c, size)
        bce = F.binary_cross_entropy_with_logits(v, 1 - bits, reduction="none")
        per = per + (bce * valid).sum((1, 2)) / valid.sum((1, 2)).clamp(min=1)
    return per


def loss_for(name, model, lr, hr, cen, bits, rng, side=None):
    if name.startswith("ours"):
        return loss_ours(name, model, lr, hr, cen, bits, side, rng)
    if name == "modcls":
        logit = model(lr)
        c128 = (cen + 0.5) / 2 - 0.5
        per = F.binary_cross_entropy_with_logits(sample_at(logit, c128, 128), bits,
                                                 reduction="none").mean((1, 2))
        return per
    mask = center_mask(cen, 256) if name == "tanaka" else None
    lr, hr, mask = crop_patch(lr, hr, mask, rng)
    out = model(lr)
    if name == "mosaic":
        per = sum((o - hr).abs().mean((1, 2, 3)) for o in out)
    elif name == "tanaka":
        per = ((1 + 4 * mask) * (out - hr) ** 2).mean((1, 2, 3))
    else:
        per = (out - hr).abs().mean((1, 2, 3))
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("net")
    ap.add_argument("--data", default="hard")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--ohem", action="store_true")
    ap.add_argument("--init", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gain", type=float, default=0.0)
    ap.add_argument("--select", choices=("both", "synth"), default="both",
                    help="both keeps the 003+synthetic checkpoint; synth ignores 003")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    tag = args.tag or "%s_%s" % (args.net, args.data)
    rng = random.Random(0)
    random.seed(0)
    torch.manual_seed(0)
    model = nets.build(args.net)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu", weights_only=True))
    if args.net == "mosaic":
        model.all_steps = True
    ds = QRSet(args.data, gain=args.gain)
    params = [p for p in model.parameters() if p.requires_grad]
    lr0 = LR0.get(args.net, 1e-3)
    opt = torch.optim.Adam(params, lr=lr0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    CKPT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    gen = batches(ds, rng)
    best = (-1, 1e9)
    log = []
    t0 = time.time()
    run = 0.0
    for step in range(1, args.steps + 1):
        model.train()
        if args.net == "mosaic":
            model.all_steps = True
        lr, hr, cen, bits, side = next(gen)
        per = loss_for(args.net, model, lr, hr, cen, bits, rng, side)
        if args.ohem:
            k = max(1, len(per) // 2)
            loss = per.topk(k).values.mean()
        else:
            loss = per.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run += loss.item()
        if step % EVAL == 0 or step == args.steps:
            if args.net == "mosaic":
                model.all_steps = False
            model.eval()
            score = slot.quick_eval(args.net, model, tag)
            entry = {"step": step, "loss": run / EVAL, "sec": round(time.time() - t0), **score}
            log.append(entry)
            print(json.dumps(entry), flush=True)
            picked = score["synth"] if args.select == "synth" else score["v003"] + score["synth"]
            key = (picked, -run)
            if key[0] > best[0] or (key[0] == best[0] and -key[1] < best[1]):
                best = (key[0], -key[1])
                torch.save(model.state_dict(), CKPT / (tag + ".pt"))
            run = 0.0
    (LOGS / (tag + ".json")).write_text(json.dumps(
        {"net": args.net, "data": args.data, "steps": args.steps, "ohem": args.ohem,
         "gain": args.gain, "select": args.select,
         "lr0": lr0, "log": log, "best": best[0]}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
