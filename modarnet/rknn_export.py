"""Export fused ModARNet ONNX to RK3568 INT8 RKNN using rknn-toolkit2 1.5.

Usage (inside rknn-toolkit2 1.5 Python environment):
    python rknn_export.py --onnx models/modarnet_deploy.onnx --calib calib.txt --out models/modarnet_int8_rk3568.rknn
"""
import argparse
from rknn.api import RKNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--calib", required=True, help="Text file listing 1x1x128x128 .npy calibration samples")
    ap.add_argument("--out", required=True)
    ap.add_argument("--platform", default="rk3568")
    args = ap.parse_args()

    rknn = RKNN(verbose=False)
    rknn.config(mean_values=[[0]], std_values=[[255]], target_platform=args.platform)
    assert rknn.load_onnx(model=args.onnx) == 0, "load_onnx failed"
    assert rknn.build(do_quantization=True, dataset=args.calib) == 0, "INT8 build failed"
    assert rknn.export_rknn(args.out) == 0, "export_rknn failed"
    rknn.release()
    print(f"Exported RKNN INT8 model -> {args.out}")


if __name__ == "__main__":
    main()
