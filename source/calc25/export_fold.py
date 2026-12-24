"""Export one trained fold to ONNX and a 32-image PTQ calibration list.

The board graph is 128x128. BarBeR test crops are 134; the center 128 matches
the 3-pixel border removed after x2 in the PC evaluation.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [r"C:\py\calc15", str(ROOT.parent / "calc17"), str(ROOT.parent / "calc16"),
                str(ROOT.parent / "qr_research" / "ext" / "mosaic-sr"),
                str(ROOT.parent / "qr_research" / "ext" / "mosaic-sr" / "3rd-party")]

import train_barber as tb  # noqa: E402
from barber_data import test_levels  # noqa: E402
from common import ckpt_path, train_npz  # noqa: E402
from models_qr import build_train, deploy  # noqa: E402

CALIB = 32


def load_deploy(net, fold):
    model, _opt, _sched, _kind, _when = build_train(net)
    blob = torch.load(ckpt_path(net, fold), map_location="cpu", weights_only=False)
    if int(blob["step"]) < tb.STEPS:
        raise SystemExit("checkpoint not finished: %s fold %d step %s" % (net, fold, blob["step"]))
    model.load_state_dict(blob["model"])
    return deploy(net, model)


def write_calib(fold, dest):
    data = np.load(train_npz(fold), allow_pickle=True)
    crops = list(data["crop"])
    ppe = np.array(data["ppe"], np.float32)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ppe), size=min(CALIB, len(ppe)), replace=False)
    dest.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, index in enumerate(pick):
        levels = test_levels(crops[int(index)], float(ppe[int(index)]))
        image = levels[3][3:131, 3:131]
        if image.shape != (128, 128):
            raise SystemExit("calib shape %s" % (image.shape,))
        arr = image.astype(np.float32)[None, None]
        path = dest / ("c%03d.npy" % i)
        np.save(path, np.ascontiguousarray(arr))
        text = path.resolve().as_posix()
        lines.append("/mnt/%s%s" % (text[0].lower(), text[2:]))
    return lines


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: export_fold.py NET FOLD")
    net, fold = sys.argv[1], int(sys.argv[2])
    out = ROOT / "onnx"
    out.mkdir(parents=True, exist_ok=True)
    tag = "%s_f%d" % (net, fold)
    model = load_deploy(net, fold)
    path = out / (tag + ".onnx")
    x = torch.rand(1, 1, 128, 128)
    with torch.no_grad():
        ref = model(x)
    torch.onnx.export(model, x, str(path), input_names=["input"], output_names=["output"],
                      opset_version=12, dynamo=False)
    lines = write_calib(fold, out / "calib" / ("f%d" % fold))
    calib = out / ("calib_f%d.txt" % fold)
    calib.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"net": net, "fold": fold, "onnx": path.name, "out": list(ref.shape),
                      "calib": len(lines)}), flush=True)


if __name__ == "__main__":
    main()
