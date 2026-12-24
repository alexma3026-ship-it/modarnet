"""Export the table 1 networks to ONNX for rknn-toolkit2, plus calibration
and evaluation inputs for the RKNN simulator.

RepConv and ECBSR branches are folded into single convolutions first, so the
board runs the deploy-time graph. Inputs are NHWC uint8-range float arrays:
channel 0 the grey crop, channel 1 (conditioned nets) side/256*255.

Writes onnx/<entry>.onnx, onnx/calib/*.npy (1xCx128x128, as rknn-toolkit2 1.5
wants) + onnx/calib_<C>.txt (WSL paths), onnx/eval_inputs.npz.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import nets  # noqa: E402
import table1  # noqa: E402
from common import read_gray, wsl_path  # noqa: E402
from qrdata import load  # noqa: E402

ONNX = ROOT / "onnx"
CALIB_SYNTH = 100


def deploy(net, model):
    if net == "ecbsr":
        from ECBSR.plainsr import PlainSR
        from reparameterize import reparameterize_ECBSR
        plain = PlainSR(module_nums=4, channel_nums=16, act_type="prelu", scale=2, colors=1)
        model = reparameterize_ECBSR(model, plain)
    nets.fuse_all(model)
    if net == "mosaic":
        model.all_steps = False
    model.eval()
    return model


def channels(model):
    return 2 if getattr(model, "cond", False) else 1


def export(entry):
    model, _fn = table1.load_entry(entry)
    if model is None:
        print(entry, "skipped (no torch model or weights)")
        return None
    net = table1.ENTRIES[entry][0] if entry in table1.ENTRIES else entry.split("@")[0]
    model = deploy(net, model)
    c = channels(model)
    ONNX.mkdir(parents=True, exist_ok=True)
    path = ONNX / (entry + ".onnx")
    x = torch.rand(1, c, 128, 128)
    with torch.no_grad():
        ref = model(x)
    torch.onnx.export(model, x, str(path), input_names=["input"], output_names=["output"],
                      opset_version=12, dynamo=False)
    print(entry, "->", path.name, "channels", c, "out", tuple(ref.shape), flush=True)
    rows = json.loads((ROOT / "results" / "frames.json").read_text(encoding="utf-8"))
    row = next(r for r in rows if r["set"] == "v003")
    raw = read_gray(row["crop"])[..., None]
    if c == 2:
        raw = np.concatenate([raw, np.full_like(raw, round(min(row["side"] / 256.0, 1.0) * 255))], -1)
    (ONNX / (entry + ".in")).write_bytes(np.ascontiguousarray(raw, np.uint8).tobytes())
    return {"entry": entry, "net": net, "channels": c, "onnx": wsl_path(path)}


def eval_inputs():
    rows = json.loads((ROOT / "results" / "frames.json").read_text(encoding="utf-8"))
    imgs = [read_gray(r["crop"]) for r in rows]
    sides = [float(r["side"]) for r in rows]
    names = ["real:" + r["stem"] for r in rows]
    d = load("hard_test")
    imgs += list(d["lr"])
    sides += [float(s) for s in d["side"]]
    names += ["synth:%04d" % i for i in range(len(d["lr"]))]
    np.savez_compressed(ONNX / "eval_inputs.npz", img=np.stack(imgs).astype(np.uint8),
                        side=np.array(sides, np.float32), name=np.array(names))
    return len(names)


def calib():
    folder = ONNX / "calib"
    folder.mkdir(parents=True, exist_ok=True)
    rows = json.loads((ROOT / "results" / "frames.json").read_text(encoding="utf-8"))
    items = [(read_gray(r["crop"]), float(r["side"])) for r in rows if r["set"] == "v003"]
    d = load("hard")
    rng = np.random.default_rng(0)
    for i in rng.choice(len(d["lr"]), CALIB_SYNTH, replace=False):
        items.append((d["lr"][i], float(d["side"][i])))
    for c in (1, 2):
        lines = []
        for k, (g, s) in enumerate(items):
            arr = g.astype(np.float32)[..., None]
            if c == 2:
                arr = np.concatenate([arr, np.full_like(arr, round(min(s / 256.0, 1.0) * 255.0))], -1)
            p = folder / ("c%d_%03d.npy" % (c, k))
            np.save(p, np.ascontiguousarray(arr.transpose(2, 0, 1)[None]))
            lines.append(wsl_path(p))
        (ONNX / ("calib_%d.txt" % c)).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(items)


def main():
    entries = sys.argv[1:] or [e for e in table1.ENTRIES if e not in ("bilinear", "wechat_sr")]
    ONNX.mkdir(parents=True, exist_ok=True)
    manifest_path = ONNX / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    for e in entries:
        m = export(e)
        if m:
            manifest[e] = m
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    if not (ONNX / "eval_inputs.npz").is_file():
        print("eval inputs", eval_inputs())
    print("calib", calib())


if __name__ == "__main__":
    main()
