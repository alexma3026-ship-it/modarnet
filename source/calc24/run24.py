"""Calc24 single-factor ablations for ModARNet:
1. ours_l1_single112: remove half-resolution branch (down/mid/up), keep equal depth (5 body RepConv blocks)
   and c=47 so training parameter count matches full ModARNet (~113.4k vs 111.8k; deploy ~101.6k vs ~102.0k).
2. ours_l1_gray: full ModARNet (cond=False, L1 loss), same 4000 hard samples, but replace the binary
   module target B(x) with the un-thresholded continuous high-res grayscale target (matching sample dark/white levels).

Usage:
    python calc24/run24.py train ours_l1_single112 --gain 0.0
    python calc24/run24.py train ours_l1_single112_gain --gain 0.5
    python calc24/run24.py train ours_l1_gray --gain 0.0
    python calc24/run24.py train ours_l1_gray_gain --gain 0.5
    python calc24/run24.py eval [entries...]
    python calc24/run24.py export [entries...]
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CALC16 = REPO / "calc16"
sys.path.insert(0, str(REPO / "calc15"))
sys.path.insert(0, str(CALC16))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import os  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import common  # noqa: E402
import check_rect_c  # noqa: E402
if os.name != "nt":
    _orig_read_gray = common.read_gray

    def _wsl_read_gray(path):
        s = str(path)
        if len(s) >= 2 and s[1] == ":":
            s = "/mnt/%s%s" % (s[0].lower(), s[2:].replace("\\", "/"))
        return _orig_read_gray(s)

    common.read_gray = _wsl_read_gray

    def _run_c_linux(paths):
        import subprocess
        out = {}
        bin_path = common.wsl_path(CALC16 / "c" / "rect_test_pc")
        for k in range(0, len(paths), 200):
            part = paths[k:k + 200]
            cmd = [bin_path] + [common.wsl_path(p) for p in part]
            text = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, encoding="utf-8", errors="replace").stdout
            for line in text.splitlines():
                if line.startswith("CSV,"):
                    f = line[4:].split(",", 6)
                    out[f[0]] = {"found": int(f[1]), "us": int(f[2]), "orig": f[5], "rect": f[6]}
        return out

    check_rect_c.run_c = _run_c_linux

import nets  # noqa: E402
import evalkit  # noqa: E402
import qrdata  # noqa: E402
import slot  # noqa: E402
import table1  # noqa: E402
import train_sr  # noqa: E402
import export_onnx  # noqa: E402

if os.name != "nt":
    evalkit.read_gray = common.read_gray
    slot.read_gray = common.read_gray
    table1.read_gray = common.read_gray
    export_onnx.read_gray = common.read_gray


class SingleScaleModARNet(nn.Module):
    """Equal-depth, equal-parameter single-scale counterpart of ModARNet (no down/mid/up branch).
    Full ModARNet has stem + (3 mid + 2 body = 5 RepConv blocks) + head = 111,832 train params (101,956 deploy).
    With c=47 and 5 full-res RepConv blocks: 113,372 train params (101,620 deploy).
    """

    def __init__(self, c=47, blocks=5):
        super().__init__()
        self.cond = False
        self.stem = nn.Sequential(nets.RepConv(1, c), nn.ReLU(inplace=True))
        self.body = nn.Sequential(*[nn.Sequential(nets.RepConv(c, c), nn.ReLU(inplace=True))
                                    for _ in range(blocks)])
        self.head = nn.Sequential(nets.RepConv(c, 4), nn.PixelShuffle(2))
        self.logits = False

    def forward(self, x):
        logit = self.head(self.body(self.stem(x)))
        return logit if self.logits else torch.sigmoid(logit)


_orig_build = nets.build


def build24(name):
    if name in ("ours_l1_single112", "ours_l1_single112_gain"):
        return SingleScaleModARNet(c=47, blocks=5)
    if name in ("ours_l1_gray", "ours_l1_gray_gain"):
        return nets.ModARNet(cond=False)
    return _orig_build(name)


nets.build = build24


def gray_target(grid, quad256, dark, white, size=qrdata.OUT):
    """Un-binarized sharp grayscale code at the sample's true dark/white levels (clipped to [0,255])."""
    sharp = cv2.resize(grid, (grid.shape[1] * qrdata.CELL, grid.shape[0] * qrdata.CELL),
                       interpolation=cv2.INTER_NEAREST)
    a = qrdata.BORDER * qrdata.CELL
    b = (qrdata.BORDER + qrdata.MODULES) * qrdata.CELL
    src = np.array([[a, a], [b, a], [b, b], [a, b]], np.float32)
    matrix = cv2.getPerspectiveTransform(src, np.asarray(quad256, np.float32))
    warped = cv2.warpPerspective(sharp.astype(np.float32), matrix, (size, size),
                                 flags=cv2.INTER_AREA,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=255.0) / 255.0
    top = float(white)
    img = float(dark) + (top - float(dark)) * warped
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


class GrayQRSet(qrdata.QRSet):
    """Same 4000 hard samples and augmentations as QRSet, but HR is continuous grayscale instead of {0, 255}."""

    def __init__(self, name, flip=True, gain=0.0):
        super().__init__(name, flip=flip, gain=gain)
        d = qrdata.load(name)
        self.dark = d["dark"]
        self.white = d["white"]

    def __getitem__(self, i):
        lr = self.lr[i]
        grid = self.grid[i]
        quad = self.quad[i].astype(np.float64)
        hr = gray_target(grid, quad, self.dark[i], self.white[i])
        cen = qrdata.centers256(quad)
        bits = qrdata.truth_bits(grid)
        if self.flip and random.random() < 0.5:
            lr = lr[:, ::-1]
            hr = hr[:, ::-1]
            cen = cen[:, ::-1].copy()
            cen[..., 0] = qrdata.OUT - 1 - cen[..., 0]
            bits = bits[:, ::-1]
        if self.gain and random.random() < self.gain:
            lr = np.clip(lr * random.uniform(0.25, 1.0) + random.uniform(0, 20), 0, 255)
            lr = np.round(lr).astype(np.uint8)
        return (torch.from_numpy(np.ascontiguousarray(lr)).float().div(255).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(hr)).float().div(255).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(cen)),
                torch.from_numpy(np.ascontiguousarray(bits)).float(),
                torch.tensor(float(self.side[i])))


ENTRIES24 = {
    "ours_l1_single112": ("ours_l1_single112", "ours_l1_single112_hard"),
    "ours_l1_single112_gain": ("ours_l1_single112", "ours_l1_single112_gain_hard"),
    "ours_l1_gray": ("ours_l1_gray", "ours_l1_gray_hard"),
    "ours_l1_gray_gain": ("ours_l1_gray", "ours_l1_gray_gain_hard"),
}
for k, v in ENTRIES24.items():
    table1.ENTRIES.setdefault(k, v)


def count_params(model):
    train_p = sum(p.numel() for p in model.parameters())
    m_copy = build24("ours_l1_single112") if isinstance(model, SingleScaleModARNet) else nets.ModARNet(cond=False)
    m_copy.load_state_dict(model.state_dict())
    for mod in m_copy.modules():
        if isinstance(mod, nets.RepConv):
            mod.fuse()
            del mod.k3, mod.k1
    deploy_p = sum(p.numel() for p in m_copy.parameters())
    return train_p, deploy_p


def train_one(entry, steps=3000, gain=0.0, threads=8):
    net_name, tag = ENTRIES24[entry]
    torch.set_num_threads(threads)
    rng = random.Random(0)
    random.seed(0)
    torch.manual_seed(0)
    model = nets.build(net_name)
    train_p, deploy_p = count_params(model)
    print(f"[{entry}] train_params={train_p}, deploy_params={deploy_p}, gain={gain}", flush=True)
    ds = GrayQRSet("hard", gain=gain) if "gray" in entry else qrdata.QRSet("hard", gain=gain)
    params = [p for p in model.parameters() if p.requires_grad]
    lr0 = 1e-3
    opt = torch.optim.Adam(params, lr=lr0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    train_sr.CKPT.mkdir(parents=True, exist_ok=True)
    out_dir = HERE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    gen = train_sr.batches(ds, rng)
    best = (-1, 1e9)
    log = []
    t0 = time.time()
    run_loss = 0.0
    for step in range(1, steps + 1):
        model.train()
        lr, hr, cen, bits, side = next(gen)
        per = train_sr.loss_ours("ours_l1", model, lr, hr, cen, bits, side, rng)
        loss = per.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run_loss += loss.item()
        if step % train_sr.EVAL == 0 or step == steps:
            model.eval()
            score = slot.quick_eval(net_name, model, tag)
            rec = {"step": step, "loss": round(run_loss / train_sr.EVAL, 5),
                   "sec": round(time.time() - t0), **score}
            log.append(rec)
            print(f"[{entry}] " + json.dumps(rec), flush=True)
            picked = score["v003"] + score["synth"]
            key = (picked, -run_loss)
            if key[0] > best[0] or (key[0] == best[0] and -key[1] < best[1]):
                best = (key[0], -key[1])
                torch.save(model.state_dict(), train_sr.CKPT / (tag + ".pt"))
            run_loss = 0.0
    (out_dir / (tag + "_train.json")).write_text(json.dumps({
        "entry": entry, "net": net_name, "tag": tag, "steps": steps, "gain": gain,
        "train_params": train_p, "deploy_params": deploy_p,
        "best": best[0], "log": log,
    }, indent=2), encoding="utf-8")


def heldout_stats(entry):
    path = CALC16 / "results" / "table1" / (entry + ".json")
    if not path.is_file():
        return None
    res = json.loads(path.read_text(encoding="utf-8"))
    rows_all = [s for s in res["synth"] if s["valid"]]
    rows_365 = [s for i, s in enumerate(res["synth"]) if 200 <= i < 600 and s["valid"]]
    route = table1.routed(res)
    real = [r for r in res["rows"] if not r["grid"]]
    v2 = [r for r in real if r["set"] == "v002"]
    v3 = [r for r in real if r["set"] == "v003"]
    return {
        "entry": entry,
        "synth541_zx": sum(s["zx"] for s in rows_all),
        "synth541_rect": sum(s["rect"] for s in rows_all),
        "heldout365_zx": sum(s["zx"] for s in rows_365),
        "heldout365_rect": sum(s["rect"] for s in rows_365),
        "v002_zx": sum(r["zx"] for r in v2),
        "v002_wx": sum(max(r["wx"], 0) for r in v2),
        "v002_rect": sum(r["rect"] for r in v2),
        "v002_casc": sum(route[0]["v002"]) if route else 0,
        "v003_zx": sum(r["zx"] for r in v3),
        "v003_rect": sum(r["rect"] for r in v3),
    }


def run_entry_fast(entry):
    """Same as table1.run_entry, without the discarded soft-erasure loop."""
    out_file = table1.OUT / (entry + ".json")
    if entry.endswith("_int8"):
        _model, fn = None, table1.int8_fn(entry[:-5])
    else:
        _model, fn = table1.load_entry(entry)
    if fn is None:
        print(entry, "no weights, skipped", flush=True)
        return None
    rows = table1.evalkit.score(entry, fn)
    synth = table1.synth_scores(entry, fn, None)
    result = table1.add_rect({"entry": entry, "rows": rows, "synth": synth})
    table1.OUT.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(result), encoding="utf-8")
    return result


def eval_entries(entries):
    out_dir = HERE / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for e in entries:
        res = run_entry_fast(e)
        if res:
            print(table1.summary_line(res), flush=True)
    compare_keys = [
        "ours_l1_nocond",
        "ours_l1_nocontext",
        "ours_l1_single112",
        "ours_l1_gray",
        "ours_l1_nocond_gain",
        "ours_l1_nocond_gain_int8",
        "ours_l1_single112_gain",
        "ours_l1_single112_gain_int8",
        "ours_l1_gray_gain",
        "ours_l1_gray_gain_int8",
    ]
    lines = [
        "# Calc24 单因素消融结果汇总",
        "",
        "| 条目 | 合成 541 (zx / rect) | 留出 365 (zx / rect) | 测试录像 68 (zx / wx / rect / casc) | 标定录像 23 (zx / rect) |",
        "| --- | --- | --- | --- | --- |",
    ]
    summary = {}
    for k in compare_keys:
        st = heldout_stats(k)
        if st is None:
            continue
        summary[k] = st
        lines.append(
            f"| {k} | {st['synth541_zx']} / {st['synth541_rect']} | "
            f"{st['heldout365_zx']} / {st['heldout365_rect']} | "
            f"{st['v002_zx']} / {st['v002_wx']} / {st['v002_rect']} / {st['v002_casc']} | "
            f"{st['v003_zx']} / {st['v003_rect']} |"
        )
    md = "\n".join(lines) + "\n"
    (out_dir / "ablation24.md").write_text(md, encoding="utf-8")
    (out_dir / "ablation24.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(md, flush=True)


def export_entries(entries):
    manifest_path = export_onnx.ONNX / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    for e in entries:
        m = export_onnx.export(e)
        if m:
            manifest[e] = m
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_tr = sub.add_parser("train")
    p_tr.add_argument("entry", choices=list(ENTRIES24.keys()))
    p_tr.add_argument("--steps", type=int, default=3000)
    p_tr.add_argument("--gain", type=float, default=0.0)
    p_tr.add_argument("--threads", type=int, default=6)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("entries", nargs="+")

    p_ex = sub.add_parser("export")
    p_ex.add_argument("entries", nargs="+")

    args = ap.parse_args()
    if args.cmd == "train":
        train_one(args.entry, steps=args.steps, gain=args.gain, threads=args.threads)
    elif args.cmd == "eval":
        eval_entries(args.entries)
    elif args.cmd == "export":
        export_entries(args.entries)


if __name__ == "__main__":
    main()
