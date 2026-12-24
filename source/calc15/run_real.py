"""WeChat full pipeline, then the network slot, on the sets already on disk.

WeChat runs on the whole picture. The slot only sees frames where zxing found
the finder patterns and the direct decode failed: grid first, and only then
bilinear x2, the photo ESPCN, and the QR ESPCN.
"""
import csv
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2

from common import (
    PAYLOAD,
    QR_CKPT,
    ROOT,
    bilinear_256,
    crop_box,
    grid_image,
    load_models,
    read_gray,
    restore,
    to_128,
    write_pgm,
    zxing_many,
)

REPO = ROOT.parent
RESULTS = ROOT / "results"
TMP = ROOT / "tmp"
MODELS = ROOT / "wechat_models"
FRAMES = REPO / "qr_research" / "shoot" / "frames"


def file_list():
    calc10 = sorted((REPO / "calc10" / "images").glob("*.pgm"))
    v003_names = (
        REPO / "qr_research" / "data" / "shoot" / "frames" / "v003_side_files.txt"
    ).read_text(encoding="utf-8").split()
    v002_names = (REPO / "calc12" / "v002_files.txt").read_text(encoding="utf-8").split()
    v003 = [FRAMES / "VID_1791203335_003" / name for name in v003_names]
    v002 = [FRAMES / "VID_1791203225_002" / name for name in v002_names]
    return [("calc10", calc10), ("v003", v003), ("v002", v002)]


def wechat_detector():
    names = ("detect.prototxt", "detect.caffemodel", "sr.prototxt", "sr.caffemodel")
    paths = [str(MODELS / name) for name in names]
    return cv2.wechat_qrcode_WeChatQRCode(*paths)


def run_wechat(groups, detector):
    rows = []
    for tag, paths in groups:
        for path in paths:
            image = read_gray(path)
            color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            t0 = time.perf_counter()
            texts, _points = detector.detectAndDecode(color)
            ms = (time.perf_counter() - t0) * 1000.0
            got = ""
            for text in texts:
                if text:
                    got = text
                    break
            rows.append({
                "set": tag,
                "file": path.name,
                "ok": int(got == PAYLOAD),
                "ms": "%.2f" % ms,
                "text": got,
            })
        done = [r for r in rows if r["set"] == tag]
        print("wechat", tag, sum(r["ok"] for r in done), "/", len(done), flush=True)
    return rows


def run_slot(groups, photo, qr):
    direct_rows = []
    pending = []
    for tag, paths in groups:
        hits = zxing_many(paths)
        for path, hit in zip(paths, hits):
            direct_rows.append((tag, path, hit))
            if hit["loc"] and not hit["ok"]:
                pending.append((tag, path, hit))
        print("direct", tag, "located-fail", sum(
            1 for t, _p, h in direct_rows if t == tag and h["loc"] and not h["ok"]
        ), flush=True)

    jobs = []
    for index, (tag, path, hit) in enumerate(pending):
        image = read_gray(path)
        crop, _box = crop_box(image, hit["box"])
        gray128 = to_128(crop)
        banks = {
            "grid": grid_image(crop),
            "bilinear": bilinear_256(gray128),
            "photo": restore(photo, gray128),
            "qr": restore(qr, gray128),
        }
        files = {}
        for name, gray in banks.items():
            out = TMP / ("%s_%04d_%s.pgm" % (tag, index, name))
            write_pgm(out, gray)
            files[name] = out
        jobs.append({"set": tag, "file": path.name, "files": files})

    flat = []
    keys = []
    for job in jobs:
        for name in ("grid", "bilinear", "photo", "qr"):
            flat.append(job["files"][name])
            keys.append((job, name))
    hits = zxing_many(flat) if flat else []
    for (job, name), hit in zip(keys, hits):
        job[name] = int(hit["text"] == PAYLOAD)

    rows = []
    for job in jobs:
        # The slot is the preview order: grid, and a network only if grid fails.
        rows.append({
            "set": job["set"],
            "file": job["file"],
            "grid": job["grid"],
            "bilinear": job["bilinear"] if not job["grid"] else "",
            "photo": job["photo"] if not job["grid"] else "",
            "qr": job["qr"] if not job["grid"] else "",
            "bilinear_ran": job["bilinear"],
            "photo_ran": job["photo"],
            "qr_ran": job["qr"],
        })
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    groups = file_list()
    for tag, paths in groups:
        missing = [p for p in paths if not p.is_file()]
        if missing:
            raise SystemExit("missing %s (%d)" % (missing[0], len(missing)))
        print(tag, len(paths), flush=True)

    detector = wechat_detector()
    wechat_rows = run_wechat(groups, detector)
    write_csv(RESULTS / "wechat.csv", wechat_rows)

    photo, qr_net = load_models()
    slot_rows = run_slot(groups, photo, qr_net)
    write_csv(RESULTS / "slot.csv", slot_rows)

    lines = ["# calc15 电脑实测摘要", ""]
    lines.append("微信整套（OpenCV wechat_qrcode），电脑毫秒只作参考。")
    lines.append("")
    for tag, paths in groups:
        part = [r for r in wechat_rows if r["set"] == tag]
        ok = sum(r["ok"] for r in part)
        ms = [float(r["ms"]) for r in part]
        lines.append("- %s：%d/%d，中位 %.1f 毫秒" % (tag, ok, len(part), median(ms)))
    lines.append("")
    lines.append("方块在、直接失败的帧。格子解开的不再看网络；网络三列是格子失败的帧里各自解开的张数。")
    lines.append("")
    for tag, _paths in groups:
        part = [r for r in slot_rows if r["set"] == tag]
        grid_ok = sum(r["grid"] for r in part)
        rest = [r for r in part if not r["grid"]]
        lines.append(
            "- %s：定位且直接失败 %d，格子 %d，其余 %d 里双线性 %d、照片网络 %d、二维码网络 %d"
            % (
                tag, len(part), grid_ok, len(rest),
                sum(r["bilinear_ran"] for r in rest),
                sum(r["photo_ran"] for r in rest),
                sum(r["qr_ran"] for r in rest),
            )
        )
    text = "\n".join(lines) + "\n"
    (RESULTS / "real_summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print("weights", QR_CKPT.name)


if __name__ == "__main__":
    main()
