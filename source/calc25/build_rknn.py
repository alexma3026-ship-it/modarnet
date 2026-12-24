"""Quantize one ONNX file with rknn-toolkit2 1.5. Run inside /root/rknn15-venv.

    python build_rknn.py model.onnx model.rknn calib.txt
"""
import sys

from rknn.api import RKNN


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: build_rknn.py onnx rknn calib.txt")
    onnx, dest, calib = sys.argv[1:]
    rknn = RKNN(verbose=False)
    rknn.config(mean_values=[[0]], std_values=[[255]], target_platform="rk3568")
    if rknn.load_onnx(model=onnx) != 0:
        raise SystemExit("load_onnx failed")
    if rknn.build(do_quantization=True, dataset=calib) != 0:
        raise SystemExit("build failed")
    if rknn.export_rknn(dest) != 0:
        raise SystemExit("export_rknn failed")
    rknn.release()
    print("rknn", dest, flush=True)


if __name__ == "__main__":
    main()
