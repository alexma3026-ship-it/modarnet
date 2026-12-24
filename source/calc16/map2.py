"""Failure map on the turntable fitted to 003, with a cause for every failure.

Sweep: pixels per module x Gaussian blur. Pose, levels, white gain, JPEG and
motion blur are drawn from the 51 well-fitted frames of 003. For frames that
reach the network slot (located, direct fails, grid fails) the 21x21 module
centres are sampled on the 128 crop and on the network output, and the
result is cast into codewords:

  net        the QR ESPCN output reads
  sample     ideal sampling at true centres with Otsu already gives <= 5 bad
             codewords: the information is there, the slot loses it
  erase      more than 4 bad codewords, but erasing the least confident ones
             meets 2e + f <= 10
  info       neither: not enough left in the 128 crop
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import (  # noqa: E402
    crop_box, grid_image, load_models, otsu_mask, read_gray, restore, to_128, write_pgm,
    zxing_many,
)
import qrmap  # noqa: E402
from turntable2 import (  # noqa: E402
    BORDER, PAYLOAD, module_centers, payload_grid, quad_from_pose, render, symbol_modules,
)

RESULTS = ROOT / "results"
TMP = ROOT / "tmp" / "map2"
PPMS = [1.6, 1.8, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.4, 3.8, 4.4, 5.0, 5.6]
BLURS = [0.4, 0.8, 1.2, 1.6, 2.0, 2.5, 3.0]
PER_CELL = 6
KINDS = ["direct", "grid", "net", "sample", "erase", "info", "noloc"]
COLORS = {
    "direct": (80, 160, 80), "grid": (80, 200, 230), "net": (60, 140, 230),
    "sample": (200, 120, 200), "erase": (200, 80, 60), "info": (50, 50, 200),
    "noloc": (170, 170, 170),
}


def good_frames():
    fits = json.loads((RESULTS / "calib_003.json").read_text(encoding="utf-8"))
    return [f for f in fits if f["ncc"] >= 0.5]


def self_check(grid):
    """Flip whole codewords on a clean render and see where zxing stops."""
    sym = grid[BORDER:-BORDER, BORDER:-BORDER]
    paths = []
    rng = np.random.default_rng(3)
    for flips in range(0, 9):
        g = grid.copy()
        picks = rng.choice(qrmap.CODEWORDS, flips, replace=False)
        s = g[BORDER:-BORDER, BORDER:-BORDER]
        for k in picks:
            s[qrmap.CW == k] = 255 - sym[qrmap.CW == k]
        big = cv2.resize(g, (g.shape[1] * 8, g.shape[0] * 8), interpolation=cv2.INTER_NEAREST)
        path = TMP / ("check_%d.pgm" % flips)
        write_pgm(path, big)
        paths.append(path)
    return [int(h["text"] == PAYLOAD) for h in zxing_many(paths)]


def sample_modules(gray, centers):
    pts = centers.astype(np.float32)
    vals = cv2.remap(gray.astype(np.float32), pts[..., 0], pts[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
    return vals


def judge(vals, truth_dark, thresh):
    dark = vals <= thresh
    wrong = dark != truth_dark
    conf = np.abs(vals - thresh)
    cw_wrong = qrmap.codeword_errors(wrong)
    cw_conf = qrmap.codeword_conf(conf)
    return wrong, cw_wrong, cw_conf, conf


def into_crop(centers, box, side):
    x0, y0, x1, y1 = box
    out = np.empty_like(centers)
    out[..., 0] = (centers[..., 0] + 0.5 - x0) * side / max(x1 - x0, 1) - 0.5
    out[..., 1] = (centers[..., 1] + 0.5 - y0) * side / max(y1 - y0, 1) - 0.5
    return out


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    grid = payload_grid()
    modules = symbol_modules(grid)
    truth_dark = grid[BORDER:-BORDER, BORDER:-BORDER] < 128
    check = self_check(grid)
    print("self check, flipped codewords 0..8 -> read:", check)

    frames = good_frames()
    _photo, qr_net = load_models()
    rng = np.random.default_rng(11)
    specs = []
    for ppm in PPMS:
        for blur in BLURS:
            for rep in range(PER_CELL):
                ref = frames[rng.integers(len(frames))]
                cx = 240 + rng.uniform(-20, 20)
                cy = 320 + rng.uniform(-20, 20)
                quad = quad_from_pose(cx, cy, ppm, ref["rot"], ref["top_bottom"],
                                      ref["left_right"], modules)
                specs.append({
                    "ppm": ppm, "blur": blur, "rep": rep, "ref": ref["file"],
                    "dark": ref["dark"], "white": ref["white"], "jpeg": ref["jpeg"],
                    "motion": ref["motion"], "motion_angle": float(rng.choice([0, 45, 90, 135])),
                    "quad": quad,
                })
    paths = []
    for k, s in enumerate(specs):
        img = render(grid, s["quad"], s["blur"], s["dark"], 255.0, 0.0,
                     np.random.default_rng(k), white=s["white"], jpeg=s["jpeg"],
                     motion=s["motion"], motion_angle=s["motion_angle"])
        p = TMP / ("m%03d.pgm" % k)
        write_pgm(p, img)
        paths.append(p)
    direct = zxing_many(paths)

    jobs = []
    for k, (s, hit) in enumerate(zip(specs, direct)):
        s["located"] = hit["loc"]
        s["status"] = "direct" if hit["text"] == PAYLOAD else ("noloc" if not hit["loc"] else None)
        if s["status"]:
            continue
        image = read_gray(paths[k])
        crop, box = crop_box(image, hit["box"])
        g128 = to_128(crop)
        out = restore(qr_net, g128)
        gp = TMP / ("g_%03d.pgm" % k)
        npth = TMP / ("n_%03d.pgm" % k)
        write_pgm(gp, grid_image(crop))
        write_pgm(npth, out)
        centers = module_centers(s["quad"], modules)
        c128 = into_crop(centers, box, 128)
        c256 = into_crop(centers, box, 256)
        lr_vals = sample_modules(g128, c128)
        _b, lr_t = otsu_mask(g128)
        nv = sample_modules(out, c256)
        _b, net_t = otsu_mask(out)
        jobs.append((k, gp, npth, lr_vals, lr_t, nv, net_t, c128))
    flat = [p for j in jobs for p in (j[1], j[2])]
    got = zxing_many(flat) if flat else []
    for i, (k, _g, _n, lr_vals, lr_t, nv, net_t, c128) in enumerate(jobs):
        s = specs[k]
        grid_ok = got[2 * i]["text"] == PAYLOAD
        net_ok = got[2 * i + 1]["text"] == PAYLOAD
        wrong, cw_wrong, cw_conf, _c = judge(lr_vals, truth_dark, lr_t)
        nwrong, ncw_wrong, ncw_conf, _nc = judge(nv, truth_dark, net_t)
        best_cw = min(int(qrmap.codeword_errors((lr_vals <= t) != truth_dark).sum())
                      for t in range(0, 256, 4))
        pitch = 128.0 / modules
        frac = c128 - np.round(c128)
        s.update({
            "lr_mod_err": int(wrong.sum()), "lr_cw_err": int(cw_wrong.sum()),
            "lr_cw_err_best_t": best_cw,
            "net_mod_err": int(nwrong.sum()), "net_cw_err": int(ncw_wrong.sum()),
            "phase": float(np.median(np.hypot(frac[..., 0], frac[..., 1]) / pitch)),
        })
        ok_e, f_e = qrmap.fixable_erasure(cw_wrong, cw_conf)
        ok_ne, f_ne = qrmap.fixable_erasure(ncw_wrong, ncw_conf)
        s["lr_erase_ok"], s["lr_erase_f"] = int(ok_e), f_e
        s["net_erase_ok"], s["net_erase_f"] = int(ok_ne), f_ne
        if grid_ok:
            s["status"] = "grid"
        elif net_ok:
            s["status"] = "net"
        elif qrmap.fixable_plain(cw_wrong):
            s["status"] = "sample"
        elif ok_e:
            s["status"] = "erase"
        else:
            s["status"] = "info"
        s["reached_net"] = int(not grid_ok)

    fields = ["ppm", "blur", "rep", "ref", "dark", "white", "jpeg", "motion", "motion_angle",
              "located", "status", "reached_net", "lr_mod_err", "lr_cw_err", "lr_cw_err_best_t",
              "net_mod_err", "net_cw_err", "phase", "lr_erase_ok", "lr_erase_f",
              "net_erase_ok", "net_erase_f"]
    with (RESULTS / "map2.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(specs)
    draw(specs)
    summary(specs, check)


def draw(specs):
    cell = 60
    left, top = 60, 30
    h = top + cell * len(BLURS) + 10
    w = left + cell * len(PPMS) + 10
    canvas = np.full((h, w, 3), 255, np.uint8)
    for i, ppm in enumerate(PPMS):
        cv2.putText(canvas, "%.1f" % ppm, (left + i * cell + 14, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    for j, blur in enumerate(BLURS):
        cv2.putText(canvas, "%.1f" % blur, (8, top + j * cell + 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        for i, ppm in enumerate(PPMS):
            part = [s for s in specs if s["ppm"] == ppm and s["blur"] == blur]
            x = left + i * cell
            y = top + j * cell
            for r, s in enumerate(part):
                yy = y + 2 + r * ((cell - 6) // PER_CELL)
                canvas[yy: yy + (cell - 6) // PER_CELL - 1, x + 2: x + cell - 4] = COLORS[s["status"]]
    legend_y = h - 4
    canvas = cv2.copyMakeBorder(canvas, 0, 40, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    x = 8
    for kind in KINDS:
        cv2.rectangle(canvas, (x, legend_y + 14), (x + 14, legend_y + 28), COLORS[kind], -1)
        cv2.putText(canvas, kind, (x + 18, legend_y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (0, 0, 0), 1, cv2.LINE_AA)
        x += 18 + 9 * len(kind) + 12
    cv2.imwrite(str(RESULTS / "map2.png"), canvas)


def summary(specs, check):
    lines = ["# 标定后失效图", ""]
    lines.append("码字自检：清晰图上翻转 0 到 8 个整码字，zxing 读出 %s。" % check)
    lines.append("")
    lines.append("%d 张（每格像素 %d 档 x 模糊 %d 档 x 每格 %d 张）。" % (
        len(specs), len(PPMS), len(BLURS), PER_CELL))
    lines.append("")
    lines.append("| 结局 | 张数 |")
    lines.append("| --- | --- |")
    for kind in KINDS:
        lines.append("| %s | %d |" % (kind, sum(s["status"] == kind for s in specs)))
    lines.append("")
    lines.append("| 每格像素 | " + " | ".join(KINDS) + " |")
    lines.append("| --- |" + " --- |" * len(KINDS))
    for ppm in PPMS:
        part = [s for s in specs if s["ppm"] == ppm]
        lines.append("| %.1f | " % ppm + " | ".join(
            str(sum(s["status"] == k for s in part)) for k in KINDS) + " |")
    slot = [s for s in specs if s.get("reached_net")]
    lines.append("")
    lines.append("送到网络的 %d 张：" % len(slot))
    if slot:
        def med(key, rows):
            vals = [r[key] for r in rows]
            return float(np.median(vals)) if vals else float("nan")
        net_ok = [s for s in slot if s["status"] == "net"]
        net_bad = [s for s in slot if s["status"] != "net"]
        lines.append("- 错位中位：网络读出 %.3f 格，读不出 %.3f 格。" % (
            med("phase", net_ok), med("phase", net_bad)))
        lines.append("- 128 裁块按真中心采样、Otsu：坏码字中位 %.1f；换成最好的阈值 %.1f。" % (
            med("lr_cw_err", slot), med("lr_cw_err_best_t", slot)))
        lines.append("- 网络输出按真中心采样：坏码字中位 %.1f。" % med("net_cw_err", slot))
        lines.append("- 128 裁块只靠纠错能读（坏码字不超过 %d）：%d；加上按置信度擦除能读：%d。" % (
            qrmap.ERR_ONLY_M, sum(s["lr_cw_err"] <= qrmap.ERR_ONLY_M for s in slot),
            sum(s["lr_erase_ok"] for s in slot)))
        lines.append("- 网络输出按真中心：只靠纠错 %d，加擦除 %d。" % (
            sum(s["net_cw_err"] <= qrmap.ERR_ONLY_M for s in slot),
            sum(s["net_erase_ok"] for s in slot)))
    text = "\n".join(lines) + "\n"
    (RESULTS / "map2_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()


