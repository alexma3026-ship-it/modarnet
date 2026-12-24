"""Params, MACs at 128 input, and CPU seconds per training step for each net."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

import nets  # noqa: E402


def macs(model):
    x = torch.rand(1, 1, 128, 128)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    return fc.get_total_flops() / 2


def step_time(model, patch=64, batch=16, reps=3):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad] or
                           [torch.nn.Parameter(torch.zeros(1))])
    x = torch.rand(batch, 1, patch, patch)
    t = []
    for _ in range(reps + 1):
        t0 = time.time()
        y = model(x)
        if isinstance(y, list):
            y = y[-1]
        loss = y.mean()
        if loss.requires_grad:
            opt.zero_grad()
            loss.backward()
            opt.step()
        t.append(time.time() - t0)
    return min(t[1:])


def main():
    names = sys.argv[1:] or nets.TABLE1 + ["calc11"]
    out = {}
    for name in names:
        model = nets.build(name)
        params = sum(p.numel() for p in model.parameters())
        model.eval()
        m = macs(model)
        out_shape = None
        with torch.no_grad():
            y = model(torch.rand(1, 1, 128, 128))
            out_shape = tuple(y.shape)
        model.train()
        st = step_time(model)
        out[name] = {"params": params, "gmacs": round(m / 1e9, 3), "step_s": round(st, 3),
                     "out": out_shape}
        print(name, out[name], flush=True)
    path = ROOT / "results" / "bench_nets.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    old.update(out)
    path.write_text(json.dumps(old, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
