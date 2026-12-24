"""Quantization-aware fine-tuning of the fused network for RKNN INT8.

The RepConv branches are folded first. Every convolution then sees fake
quantization: weights per output channel, symmetric int8; its input per
tensor, asymmetric uint8 with an EMA of min and max (the RKNN default
scheme). Straight-through gradients. The float weights after fine-tuning are
what rknn-toolkit2 quantizes.

Usage: python qat.py [--src ours_hard] [--steps 1500] [--tag ours_qat_hard]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import nets  # noqa: E402
import slot  # noqa: E402
import train_sr  # noqa: E402
from qrdata import QRSet  # noqa: E402


def ste_round(x):
    return (x.round() - x).detach() + x


class QConv(nn.Module):
    def __init__(self, conv, momentum=0.05):
        super().__init__()
        self.conv = conv
        self.momentum = momentum
        self.register_buffer("lo", torch.tensor(0.0))
        self.register_buffer("hi", torch.tensor(1.0))
        self.register_buffer("seen", torch.tensor(0))

    def forward(self, x):
        if self.training:
            lo, hi = x.detach().min(), x.detach().max()
            if self.seen == 0:
                self.lo.copy_(lo)
                self.hi.copy_(hi)
            else:
                self.lo.mul_(1 - self.momentum).add_(self.momentum * lo)
                self.hi.mul_(1 - self.momentum).add_(self.momentum * hi)
            self.seen += 1
        lo = torch.minimum(self.lo, torch.tensor(0.0))
        hi = torch.maximum(self.hi, lo + 1e-6)
        scale = (hi - lo) / 255.0
        zero = (-lo / scale).round()
        xq = (ste_round(x / scale + zero).clamp(0, 255) - zero) * scale
        w = self.conv.weight
        ws = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8) / 127.0
        wq = ste_round(w / ws).clamp(-127, 127) * ws
        return F.conv2d(xq, wq, self.conv.bias, self.conv.stride, self.conv.padding,
                        self.conv.dilation, self.conv.groups)


def wrap(module):
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d):
            setattr(module, name, QConv(child))
        else:
            wrap(child)
    return module


def unwrap(module):
    for name, child in module.named_children():
        if isinstance(child, QConv):
            setattr(module, name, child.conv)
        else:
            unwrap(child)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="ours_hard")
    ap.add_argument("--net", default="ours")
    ap.add_argument("--data", default="hard")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--tag", default="ours_qat_hard")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gain", type=float, default=0.0)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rng = random.Random(1)
    torch.manual_seed(1)
    model = nets.build(args.net)
    model.load_state_dict(torch.load(train_sr.CKPT / (args.src + ".pt"), map_location="cpu",
                                     weights_only=True))
    nets.fuse_all(model)
    wrap(model)
    ds = QRSet(args.data, gain=args.gain)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    gen = train_sr.batches(ds, rng)
    log = []
    best = -1
    t0 = time.time()
    run = 0.0
    for step in range(1, args.steps + 1):
        model.train()
        lr, hr, cen, bits, side = next(gen)
        loss = train_sr.loss_ours(args.net, model, lr, hr, cen, bits, side, rng).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run += loss.item()
        if step % 250 == 0 or step == args.steps:
            model.eval()
            score = slot.quick_eval(args.net, model, args.tag)
            entry = {"step": step, "loss": run / 250, "sec": round(time.time() - t0), **score}
            log.append(entry)
            print(json.dumps(entry), flush=True)
            if score["v003"] + score["synth"] > best:
                best = score["v003"] + score["synth"]
                plain = unwrap(_copy(model))
                torch.save(plain.state_dict(), train_sr.CKPT / (args.tag + ".pt"))
            run = 0.0
    (train_sr.LOGS / (args.tag + ".json")).write_text(json.dumps(
        {"src": args.src, "steps": args.steps, "log": log, "best": best}, indent=1),
        encoding="utf-8")


def _copy(model):
    import copy
    return copy.deepcopy(model)


if __name__ == "__main__":
    main()
