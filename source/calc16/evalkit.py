"""One evaluation entry for every network in the slot.

Frame lists are fixed: v003 (48 located, direct-fail frames) is only for
calibration and model choice, v002 (97) is only for testing, calc10 (9) is
the synthetic set. For each frame the box comes from zxing-cpp 2.3.0. The grid
step runs first; the networks are scored on the frames where it fails.

Two rulers: zxing-cpp 2.3.0 (fits a frame on the board) and WeChat's decoder
with no networks (too slow for a frame on the board, upper bound only).
Results are also split by the longer side of the zxing box.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "calc15"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import (  # noqa: E402
    PAYLOAD,
    bilinear_256,
    crop_box,
    grid_image,
    read_gray,
    to_128,
    write_pgm,
    zxing_many,
)
from run_real import file_list  # noqa: E402

TMP = ROOT / "tmp"
RESULTS = ROOT / "results"
CACHE = RESULTS / "frames.json"
BINS = ((0, 60, "40-60"), (60, 100, "60-100"), (100, 10_000, "100+"))
SETS = ("v003", "v002", "calc10")


def size_bin(side):
    for low, high, name in BINS:
        if low <= side < high:
            return name
    return BINS[-1][2]


def frames():
    """Located, direct-fail frames with box, grid result and 128 crop path."""
    if CACHE.is_file():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    TMP.mkdir(parents=True, exist_ok=True)
    out = []
    grid_jobs = []
    for tag, paths in file_list():
        hits = zxing_many(paths)
        for path, hit in zip(paths, hits):
            if not hit["loc"] or hit["ok"]:
                continue
            image = read_gray(path)
            crop, box = crop_box(image, hit["box"])
            stem = "%s_%s" % (tag, path.stem)
            crop_path = TMP / "crop" / (stem + ".pgm")
            write_pgm(crop_path, to_128(crop))
            grid_path = TMP / "grid" / (stem + ".pgm")
            write_pgm(grid_path, grid_image(crop))
            grid_jobs.append(grid_path)
            side = max(box[2] - box[0], box[3] - box[1])
            out.append({
                "set": tag, "file": path.name, "stem": stem, "box": list(box),
                "side": int(side), "bin": size_bin(side), "crop": str(crop_path),
            })
    for row, hit in zip(out, zxing_many(grid_jobs)):
        row["grid"] = int(hit["text"] == PAYLOAD)
    RESULTS.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


_WECHAT = None


def wechat_plain():
    global _WECHAT
    if _WECHAT is None:
        _WECHAT = cv2.wechat_qrcode_WeChatQRCode("", "", "", "")
    return _WECHAT


def wechat_reads(gray):
    padded = cv2.copyMakeBorder(gray, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=255)
    texts, _ = wechat_plain().detectAndDecode(cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR))
    return int(any(t == PAYLOAD for t in texts))


def score(name, restore_fn, rows=None, wechat=True):
    """restore_fn(gray128, side=None): 128x128 uint8 -> uint8 image for the
    decoders; side is the zxing box side in preview pixels.

    Runs on every located, direct-fail frame; summaries count grid-fail frames.
    """
    rows = rows if rows is not None else frames()
    paths = []
    for row in rows:
        gray = read_gray(row["crop"])
        try:
            out = restore_fn(gray, side=row["side"])
        except TypeError:
            out = restore_fn(gray)
        path = TMP / "out" / name / (row["stem"] + ".pgm")
        write_pgm(path, out)
        paths.append(path)
    hits = zxing_many(paths)
    result = []
    for row, path, hit in zip(rows, paths, hits):
        got = dict(row)
        got["net"] = name
        got["zx"] = int(hit["text"] == PAYLOAD)
        got["wx"] = wechat_reads(read_gray(path)) if wechat else -1
        result.append(got)
    return result


def summarize(results):
    """Counts on grid-fail frames per set, and per size bin on v002."""
    table = {}
    for got in results:
        if got["grid"]:
            continue
        key = (got["net"], got["set"])
        cell = table.setdefault(key, [0, 0, 0])
        cell[0] += 1
        cell[1] += got["zx"]
        cell[2] += max(got["wx"], 0)
    return table


def write_rows(path, results):
    fields = ["net", "set", "file", "side", "bin", "grid", "zx", "wx"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)


def markdown(results, nets):
    table = summarize(results)
    lines = ["| 网络 | 003 zxing | 003 微信 | 002 zxing | 002 微信 | calc10 zxing | calc10 微信 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for net in nets:
        cells = [net]
        for tag in SETS:
            n, zx, wx = table.get((net, tag), [0, 0, 0])
            cells += ["%d/%d" % (zx, n), "%d/%d" % (wx, n)]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("002 按框边长（格子失败的帧，zxing / 微信）：")
    lines.append("")
    lines.append("| 网络 | " + " | ".join(b[2] for b in BINS) + " |")
    lines.append("| --- |" + " --- |" * len(BINS))
    for net in nets:
        cells = [net]
        for _l, _h, name in BINS:
            part = [g for g in results if g["net"] == net and g["set"] == "v002"
                    and not g["grid"] and g["bin"] == name]
            cells.append("%d / %d (%d)" % (sum(g["zx"] for g in part),
                                           sum(max(g["wx"], 0) for g in part), len(part)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def bilinear(gray128):
    return bilinear_256(gray128)


def main():
    rows = frames()
    for tag in SETS:
        part = [r for r in rows if r["set"] == tag]
        print(tag, "located-fail", len(part), "grid", sum(r["grid"] for r in part),
              "bins", {b[2]: sum(r["bin"] == b[2] for r in part) for b in BINS})
    results = score("bilinear", bilinear, rows)
    write_rows(RESULTS / "eval_bilinear.csv", results)
    print(markdown(results, ["bilinear"]))


if __name__ == "__main__":
    main()
