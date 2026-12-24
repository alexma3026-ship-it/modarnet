"""Fit the virtual turntable to recording 003, then check it against 003.

Per located frame of 003 (63 frames): symbol corners from OpenCV's
QRCodeDetector (the zxing box if that fails), dark and light levels inside the
symbol, noise on flat light areas, and blur by matching an edge statistic
against frames rendered at the same pose. Then each fitted frame is rendered
again with fresh noise and offsets and run through direct decode, grid and
the QR ESPCN, and the share of each outcome is compared with the real frames.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "calc15"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import (  # noqa: E402
    crop_box, grid_image, load_models, read_gray, restore, to_128, write_pgm, zxing_many,
)
from turntable2 import (  # noqa: E402
    PAYLOAD, payload_grid, pose_from_quad, quad_from_pose, render, symbol_modules,
)

FRAMES = REPO / "qr_research" / "shoot" / "frames" / "VID_1791203335_003"
BOARD = REPO / "qr_research" / "shoot" / "frames" / "v003_board.txt"
RESULTS = ROOT / "results"
TMP = ROOT / "tmp" / "calib"
BLURS = [round(0.2 * i, 2) for i in range(16)]
WHITES = [255.0, 300.0, 360.0, 440.0]
JPEGS = [0, 70, 45, 25]
MOTIONS = [1.0, 2.0, 3.0, 4.0]
ANGLES = [0.0, 45.0, 90.0, 135.0]
LINE = re.compile(r"QR \S+/(f\d+\.pgm) loc=(\d) ok=(\d) us=\d+ box=(\d+),(\d+),(\d+),(\d+)")


def located():
    out = []
    for line in BOARD.read_text(encoding="utf-8").splitlines():
        m = LINE.match(line.strip())
        if m and m.group(2) == "1":
            out.append((m.group(1), int(m.group(3)), tuple(int(v) for v in m.group(4, 5, 6, 7))))
    return out


def corners(image, box):
    ok, pts = cv2.QRCodeDetector().detect(image)
    if ok and pts is not None:
        quad = pts.reshape(4, 2).astype(np.float64)
        center = quad.mean(axis=0)
        x0, y0, x1, y1 = box
        if x0 - 10 <= center[0] <= x1 + 10 and y0 - 10 <= center[1] <= y1 + 10:
            return quad, "opencv"
    x0, y0, x1, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64), "box"


def quad_mask(shape, quad, shrink=0.0):
    center = quad.mean(axis=0)
    q = center + (quad - center) * (1.0 - shrink)
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(q).astype(np.int32), 1)
    return mask.astype(bool)


def levels(image, quad):
    pix = image[quad_mask(image.shape, quad, 0.05)].astype(np.float64)
    return float(np.percentile(pix, 5)), float(np.percentile(pix, 95))


def noise_level(image, quad, light, dark):
    mask = quad_mask(image.shape, quad, 0.05)
    smooth = cv2.medianBlur(image, 5).astype(np.float64)
    resid = image.astype(np.float64) - smooth
    flat = mask & (smooth > dark + 0.8 * (light - dark))
    flat = cv2.erode(flat.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if flat.sum() < 30:
        return 0.0
    return float(1.4826 * np.median(np.abs(resid[flat])))


def edge_stat(image, quad, dark, light):
    mask = quad_mask(image.shape, quad, 0.02)
    f = image.astype(np.float64)
    gx = cv2.Sobel(f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)[mask]
    return float(np.percentile(mag, 95) / max(light - dark, 1.0))


def ncc(a, b, mask):
    x = a[mask].astype(np.float64)
    y = b[mask].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    return float((x * y).sum() / max(np.sqrt((x * x).sum() * (y * y).sum()), 1e-9))


def fit_frame(image, quad, grid):
    """Grid search blur, white gain and JPEG quality by correlation with the frame.

    The corner quad is also nudged by up to half a pixel, since a small offset
    changes the correlation more than the blur does.
    """
    dark, light = levels(image, quad)
    noise = noise_level(image, quad, light, dark)
    mask = quad_mask(image.shape, quad, -0.08)
    best = None
    shifts = [(0.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 0.5), (0.0, -0.5)]
    turns = [np.roll(quad, -k, axis=0) for k in range(4)]
    best_turn = 0
    for k, turned in enumerate(turns):
        for dx, dy in shifts:
            q = turned + np.array([dx, dy])
            for blur in BLURS[::2]:
                fake = render(grid, q, blur, dark, light, noise, white=WHITES[2])
                score = ncc(fake, image, mask)
                if best is None or score > best[0]:
                    best = (score, blur, WHITES[2], 0, dx, dy)
                    best_turn = k
    quad[:] = turns[best_turn]
    best = best + (0.0, 0.0)
    _s, blur0, _w, _j, dx, dy, _m, _a = best
    q = quad + np.array([dx, dy])
    motions = [(0.0, 0.0)] + [(m, a) for m in MOTIONS for a in ANGLES]
    for blur in [b for b in BLURS if abs(b - blur0) <= 0.41]:
        for motion, angle in motions:
            for white in WHITES:
                for jpeg in JPEGS:
                    fake = render(grid, q, blur, dark, light, noise, white=white, jpeg=jpeg,
                                  motion=motion, motion_angle=angle)
                    score = ncc(fake, image, mask)
                    if score > best[0]:
                        best = (score, blur, white, jpeg, dx, dy, motion, angle)
    score, blur, white, jpeg, dx, dy, motion, angle = best
    return {"dark": dark, "light": light, "noise": noise, "blur": blur, "white": white,
            "jpeg": jpeg, "dx": dx, "dy": dy, "motion": motion, "motion_angle": angle,
            "ncc": score, "edge_real": edge_stat(image, quad, dark, light)}


def classify(paths_direct, crops, qr_net):
    """Status per rendered frame: direct, grid, net, fail, noloc."""
    hits = zxing_many(paths_direct)
    status = []
    jobs = []
    for index, (path, hit) in enumerate(zip(paths_direct, hits)):
        if hit["text"] == PAYLOAD:
            status.append("direct")
            continue
        if not hit["loc"]:
            status.append("noloc")
            continue
        image = read_gray(path)
        crop, _ = crop_box(image, hit["box"])
        g = TMP / "g" / ("g_" + path.name)
        n = TMP / "n" / ("n_" + path.name)
        write_pgm(g, grid_image(crop))
        write_pgm(n, restore(qr_net, to_128(crop)))
        jobs.append((index, g, n))
        status.append(None)
    flat = [p for _i, g, n in jobs for p in (g, n)]
    got = zxing_many(flat) if flat else []
    for k, (index, _g, _n) in enumerate(jobs):
        if got[2 * k]["text"] == PAYLOAD:
            status[index] = "grid"
        elif got[2 * k + 1]["text"] == PAYLOAD:
            status[index] = "net"
        else:
            status[index] = "fail"
    return status


def real_status(frames_info, qr_net):
    paths = [FRAMES / name for name, _ok, _box in frames_info]
    return classify(paths, None, qr_net)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    grid = payload_grid()
    modules = symbol_modules(grid)
    info = located()
    _photo, qr_net = load_models()
    fits = []
    for name, ok, box in info:
        image = read_gray(FRAMES / name)
        quad, source = corners(image, box)
        row = {"file": name, "direct": ok, "corner_src": source}
        row.update(pose_from_quad(quad, modules))
        row.update(fit_frame(image, quad, grid))
        row["quad"] = quad.round(2).tolist()
        fits.append(row)
    print("fitted", len(fits), "opencv corners", sum(r["corner_src"] == "opencv" for r in fits))

    real = real_status(info, qr_net)
    sim_paths = []
    owners = []
    rng = np.random.default_rng(7)
    repeats = 3
    for k, row in enumerate(fits):
        for rep in range(repeats):
            quad = (np.asarray(row["quad"]) + np.array([row["dx"], row["dy"]])
                    + rng.uniform(-0.5, 0.5, 2))
            fake = render(grid, quad, row["blur"], row["dark"], row["light"], row["noise"],
                          np.random.default_rng(1000 * k + rep),
                          white=row["white"], jpeg=row["jpeg"],
                          motion=row["motion"], motion_angle=row["motion_angle"])
            path = TMP / "sim" / ("s%03d_%d.pgm" % (k, rep))
            write_pgm(path, fake)
            sim_paths.append(path)
            owners.append(k)
    sim = classify(sim_paths, None, qr_net)

    for row, status in zip(fits, real):
        row["real_status"] = status
    per_frame = {}
    for k, status in zip(owners, sim):
        per_frame.setdefault(k, []).append(status)
    for k, row in enumerate(fits):
        row["sim_status"] = "|".join(per_frame[k])
    fields = ["file", "direct", "corner_src", "cx", "cy", "ppm", "rot", "top_bottom",
              "left_right", "dark", "light", "noise", "blur", "white", "jpeg", "dx", "dy",
              "motion", "motion_angle", "ncc", "edge_real", "real_status", "sim_status"]
    with (RESULTS / "calib_003.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in fits:
            writer.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    (RESULTS / "calib_003.json").write_text(json.dumps(fits, indent=1), encoding="utf-8")

    kinds = ["direct", "grid", "net", "fail", "noloc"]
    real_count = {k: real.count(k) for k in kinds}
    sim_count = {k: sim.count(k) for k in kinds}
    agree = sum(per_frame[k].count(fits[k]["real_status"]) for k in range(len(fits)))
    lines = ["# 003 标定核验", ""]
    lines.append("63 帧逐帧拟合，每帧按拟合参数重新生成 %d 张（换噪声、角点抖 0.5 像素）。" % repeats)
    lines.append("")
    lines.append("| 结局 | 实拍 63 帧 | 占比 | 合成 %d 张 | 占比 |" % len(sim))
    lines.append("| --- | --- | --- | --- | --- |")
    for k in kinds:
        lines.append("| %s | %d | %.2f | %d | %.2f |" % (
            k, real_count[k], real_count[k] / len(real), sim_count[k], sim_count[k] / len(sim)))
    lines.append("")
    lines.append("逐帧结局一致：%d/%d（%.2f）。" % (agree, len(sim), agree / len(sim)))
    for key in ("ppm", "rot", "top_bottom", "left_right", "dark", "light", "noise", "blur",
                "white", "jpeg", "motion", "ncc"):
        vals = np.array([r[key] for r in fits])
        lines.append("- %s：中位 %.3f，范围 %.3f 到 %.3f" % (key, np.median(vals), vals.min(), vals.max()))
    text = "\n".join(lines) + "\n"
    (RESULTS / "calib_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
