"""Inside the rknn-toolkit2 1.5 venv (WSL): quantize each ONNX to INT8 for
RK3568, export .rknn, and run the simulator on every evaluation input.

    python rknn_sim.py ENTRY [ENTRY ...]

Writes onnx/<entry>.rknn and onnx/<entry>_int8.npz (uint8 outputs, same
order as onnx/eval_inputs.npz). The second input channel of conditioned nets
is side/256 clipped at 1, times 255, as on the board.
"""
import json
import os
import sys

import numpy as np
from rknn.api import RKNN

ROOT = os.path.dirname(os.path.abspath(__file__))
ONNX = os.path.join(ROOT, "onnx")


def to_uint8(out):
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def run(entry, manifest, inputs):
    m = manifest[entry]
    c = m["channels"]
    rknn = RKNN(verbose=False)
    rknn.config(mean_values=[[0] * c], std_values=[[255] * c], target_platform="rk3568")
    if rknn.load_onnx(model=os.path.join(ONNX, entry + ".onnx")) != 0:
        print(entry, "load_onnx failed", flush=True)
        return
    if rknn.build(do_quantization=True, dataset=os.path.join(ONNX, "calib_%d.txt" % c)) != 0:
        print(entry, "build failed", flush=True)
        return
    out_path = os.path.join(ONNX, entry + ".rknn")
    rknn.export_rknn(out_path)
    if rknn.init_runtime() != 0:
        print(entry, "init_runtime failed", flush=True)
        return
    imgs = inputs["img"]
    sides = inputs["side"]
    outs = []
    for i in range(len(imgs)):
        x = imgs[i][None, None].astype(np.float32)
        if c == 2:
            plane = np.full_like(x, int(round(min(sides[i] / 256.0, 1.0) * 255.0)))
            x = np.concatenate([x, plane], 1)
        y = rknn.inference(inputs=[x], data_format="nchw")[0]
        y = np.asarray(y).reshape(y.shape[-2], y.shape[-1])
        outs.append(y if entry.startswith("modcls") else to_uint8(y))
        if i % 100 == 0:
            print(entry, i, flush=True)
    arr = np.stack(outs)
    np.savez_compressed(os.path.join(ONNX, entry + "_int8.npz"), out=arr)
    print(entry, "done", arr.shape, os.path.getsize(out_path), flush=True)
    rknn.release()


def main():
    manifest = json.load(open(os.path.join(ONNX, "manifest.json"), encoding="utf-8"))
    inputs = np.load(os.path.join(ONNX, "eval_inputs.npz"))
    inputs = {"img": inputs["img"], "side": inputs["side"]}
    for entry in sys.argv[1:]:
        run(entry, manifest, inputs)


if __name__ == "__main__":
    main()
