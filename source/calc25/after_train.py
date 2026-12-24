"""Wait until folds 1-3 finish training, then run INT8 on the connected board.

Recognition uses zxing-cpp on the uint8 outputs. rknn_run times are the
median and the 90th percentile on that fold. Results land in
results/board_int8_folds.md.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [r"C:\py\calc15", str(ROOT)]

from common import ALL_FOLDS, HDC, NETS, NEW_NETS, STEPS, log_path, test_npz  # noqa: E402

REMOTE = "/data/local/tmp/rknn/calc25"
WSL_PY = "/root/rknn15-venv/bin/python"
GCC = ("/root/oh/linux/src/rk3588-linux/prebuilts/gcc/linux-x86/aarch64/"
       "gcc-arm-10.3-2021.07-x86_64-aarch64-none-linux-gnu/bin/aarch64-none-linux-gnu-gcc")


def stay_awake():
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000002)


def log(text):
    path = ROOT / "results" / "board_queue.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    line = time.strftime("%H:%M:%S ") + text
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def fold_ready(net, fold):
    path = log_path(net, fold)
    if not path.is_file():
        return False
    try:
        blob = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    entries = blob.get("log") or []
    return bool(entries) and int(entries[-1]["step"]) >= STEPS


def training_ready():
    return [(net, fold) for net in NEW_NETS for fold in ALL_FOLDS if not fold_ready(net, fold)]


def run(cmd, cwd=None):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SystemExit("%s\n%s\n%s" % (" ".join(cmd), proc.stdout[-2000:], proc.stderr[-2000:]))
    return proc.stdout


def wsl(script):
    return run(["wsl", "-d", "Ubuntu-22.04", "--", "bash", "-lc", script])


def hdc(*args):
    return run([HDC, *args])


def compile_batch():
    src = "/mnt/d/project/papers/bigpaper/calc25/batch_sr.c"
    dst = "/mnt/d/project/papers/bigpaper/calc25/batch_sr"
    inc = "/mnt/d/project/papers/bigpaper/code/userspace/include"
    lib = "/mnt/d/project/papers/bigpaper/code/userspace/runtime"
    wsl("%s -O2 -o %s %s -I %s -L %s -lrknnrt" % (GCC, dst, src, inc, lib))
    log("compiled batch_sr")


def ensure_inputs(fold):
    raw = ROOT / "inputs" / ("fold%d.u8" % fold)
    meta = ROOT / "inputs" / ("fold%d.json" % fold)
    if raw.is_file() and meta.is_file():
        return json.loads(meta.read_text(encoding="utf-8"))["count"]
    data = np.load(test_npz(fold), allow_pickle=True)
    keep = data["type"] == "QR"
    images = data["ld"][keep]
    if images.ndim != 3 or images.shape[1] != 134:
        raise SystemExit("unexpected test shape %s" % (images.shape,))
    cropped = np.ascontiguousarray(images[:, 3:131, 3:131])
    raw.parent.mkdir(parents=True, exist_ok=True)
    cropped.tofile(raw)
    meta.write_text(json.dumps({"count": int(len(cropped)), "bytes": int(cropped.nbytes)}),
                    encoding="utf-8")
    log("inputs fold %d %d" % (fold, len(cropped)))
    return int(len(cropped))


def export_and_quant(net, fold):
    tag = "%s_f%d" % (net, fold)
    onnx = ROOT / "onnx" / (tag + ".onnx")
    rknn = ROOT / "onnx" / (tag + ".rknn")
    if not onnx.is_file():
        log("export %s" % tag)
        run([sys.executable, "-u", str(ROOT / "export_fold.py"), net, str(fold)])
    if not rknn.is_file():
        log("quantize %s" % tag)
        onnx_wsl = "/mnt/d/project/papers/bigpaper/calc25/onnx/%s.onnx" % tag
        rknn_wsl = "/mnt/d/project/papers/bigpaper/calc25/onnx/%s.rknn" % tag
        calib_wsl = "/mnt/d/project/papers/bigpaper/calc25/onnx/calib_f%d.txt" % fold
        wsl("%s /mnt/d/project/papers/bigpaper/calc25/build_rknn.py %s %s %s" % (
            WSL_PY, onnx_wsl, rknn_wsl, calib_wsl))
    return rknn


def pin_npu():
    script = (
        "for d in /sys/class/devfreq/*; do "
        "base=$(basename \"$d\"); name=$(cat \"$d/name\" 2>/dev/null || true); "
        "echo \"$base $name\" | grep -qi npu || echo \"$base $name\" | grep -q fde40000 || continue; "
        "if grep -q 600000000 \"$d/available_frequencies\"; then "
        "echo userspace > \"$d/governor\" 2>/dev/null || true; "
        "echo 600000000 > \"$d/min_freq\"; echo 600000000 > \"$d/max_freq\"; "
        "echo SET $(cat \"$d/cur_freq\"); "
        "else echo AVAIL $(cat \"$d/available_frequencies\"); fi; break; done"
    )
    out = hdc("shell", script)
    log("npu " + " ".join(out.split()))


def board_run(net, fold, count):
    tag = "%s_f%d" % (net, fold)
    remote_in = "%s/in.u8" % REMOTE
    remote_out = "%s/out.u8" % REMOTE
    remote_times = "%s/times.bin" % REMOTE
    local_out = ROOT / "outputs" / (tag + ".u8")
    local_times = ROOT / "outputs" / (tag + ".times")
    summary = ROOT / "outputs" / (tag + ".txt")
    if local_out.is_file() and summary.is_file():
        return summary.read_text(encoding="utf-8")
    local_out.parent.mkdir(parents=True, exist_ok=True)
    hdc("shell", "mkdir -p %s" % REMOTE)
    hdc("file", "send", str(ROOT / "batch_sr"), "%s/batch_sr" % REMOTE)
    hdc("file", "send", str(ROOT / "onnx" / (tag + ".rknn")), "%s/model.rknn" % REMOTE)
    hdc("file", "send", str(ROOT / "inputs" / ("fold%d.u8" % fold)), remote_in)
    hdc("shell", "chmod 755 %s/batch_sr" % REMOTE)
    pin_npu()
    ld = "/data/local/tmp/rknn/rknn-pack/lib/ld-linux-aarch64.so.1"
    lib = "/data/local/tmp/rknn/rknn-pack/lib"
    cmd = "%s --library-path %s %s/batch_sr %s/model.rknn %s %d %s %s" % (
        ld, lib, REMOTE, REMOTE, remote_in, count, remote_out, remote_times)
    log("board %s n=%d" % (tag, count))
    text = hdc("shell", cmd)
    hdc("file", "recv", remote_out, str(local_out))
    hdc("file", "recv", remote_times, str(local_times))
    hdc("shell", "rm -f %s/model.rknn %s %s %s" % (REMOTE, remote_in, remote_out, remote_times))
    summary.write_text(text, encoding="utf-8")
    return text


def score(net, fold, count):
    import zxingcpp
    tag = "%s_f%d" % (net, fold)
    done = ROOT / "results" / "board" / (tag + ".json")
    if done.is_file():
        return json.loads(done.read_text(encoding="utf-8"))
    raw = np.fromfile(ROOT / "outputs" / (tag + ".u8"), dtype=np.uint8)
    side = int(round((raw.size / count) ** 0.5))
    images = raw.reshape(count, side, side)
    hits = 0
    fmt = zxingcpp.BarcodeFormat.QRCode
    for image in images:
        text = ""
        for code in zxingcpp.read_barcodes(np.ascontiguousarray(image), formats=fmt, return_errors=True):
            if code.valid and code.text:
                text = code.text
                break
        if text:
            hits += 1
    times = np.fromfile(ROOT / "outputs" / (tag + ".times"), dtype=np.int64)
    summary = (ROOT / "outputs" / (tag + ".txt")).read_text(encoding="utf-8")
    row = {"net": net, "fold": fold, "count": count, "zxing": int(hits),
           "median_us": int(np.median(times)) if len(times) else None,
           "p90_us": int(np.percentile(times, 90)) if len(times) else None,
           "board": summary.strip()}
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(row, indent=1), encoding="utf-8")
    log("score %s %d/%d median %s us" % (tag, hits, count, row["median_us"]))
    return row


def write_report(rows):
    lines = ["# BarBeR 四折 QR，板上 INT8", "",
             "输入是测试裁块中心 128×128。识别数是 zxing-cpp 读到非空 QR。耗时是该折全部图像 `rknn_run` 的中位和 P90，NPU 锁在 600 MHz（若频率表里有这一档）。",
             "",
             "| 网络 | 折 | 识别 | 分母 | 中位 ms | P90 ms |",
             "| --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        med = "" if row["median_us"] is None else "%.2f" % (row["median_us"] / 1000.0)
        p90 = "" if row["p90_us"] is None else "%.2f" % (row["p90_us"] / 1000.0)
        lines.append("| %s | %d | %d | %d | %s | %s |" % (
            row["net"], row["fold"], row["zxing"], row["count"], med, p90))
    lines.append("")
    lines.append("八个网络都按同一折的训练集重训后再量化。Mosaic-SR 超出 10 ms 预算，仍列入对照。")
    lines.append("")
    (ROOT / "results" / "board_int8_folds.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    stay_awake()
    log("waiting for spanv2_c8, tsr_c8, lrsrn, mosaic on folds 0-3")
    while True:
        missing = training_ready()
        if not missing:
            break
        log("still training, missing %d" % len(missing))
        time.sleep(120)
    log("training finished")
    compile_batch()
    hdc("start")
    targets = hdc("list", "targets").strip()
    if not targets or targets == "[Empty]":
        raise SystemExit("board not connected")
    log("board " + targets.splitlines()[0])
    counts = {fold: ensure_inputs(fold) for fold in ALL_FOLDS}
    rows = []
    for net in NETS:
        for fold in ALL_FOLDS:
            export_and_quant(net, fold)
            board_run(net, fold, counts[fold])
            rows.append(score(net, fold, counts[fold]))
            write_report(rows)
    log("board queue done")


if __name__ == "__main__":
    main()
