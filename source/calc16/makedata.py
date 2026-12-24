"""Build the four training sets of equal size, plus a synthetic hard test set.

hard     poses drawn around the 51 well-fitted 003 frames; kept only if zxing
         locates the code, direct decoding fails, the grid step fails, and the
         same pose rendered sharp reads (decoder feedback)
random   the calc11 generator: whole code with quiet zone, axis aligned,
         1 to 3 px per module, Gaussian blur 0 to 1, a quarter clean
uniform  turntable poses uniform over the calibrated ranges, no filtering
patent   CN202411023028 style: angle and light features in preset ranges,
         same (angle, light) cell kept once, only readable samples kept

Usage: python makedata.py [name ...]   (default: all, plus hard_test)
"""
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import crop_box, grid_image, read_gray, to_128, write_pgm, zxing_many  # noqa: E402
from train_qr import degraded_128, sharp_256  # noqa: E402
from qrdata import DATA, MODULES, OUT, quad_into_crop, random_grid  # noqa: E402
from turntable2 import BORDER, PREVIEW, quad_from_pose, render  # noqa: E402

RESULTS = ROOT / "results"
TMP = ROOT / "tmp" / "data"
SIZE = {"hard": 4000, "random": 4000, "uniform": 4000, "patent": 4000, "hard_test": 600}
SEED = {"hard": 1, "random": 2, "uniform": 3, "patent": 4, "hard_test": 5}
CHUNK = 240
JPEGS = [0, 70, 45, 25]


def good_fits():
    fits = json.loads((RESULTS / "calib_003.json").read_text(encoding="utf-8"))
    return [f for f in fits if f["ncc"] >= 0.5]


def place(rng, ppm, rot, tb, lr, cx=None, cy=None):
    side = ppm * MODULES * 1.3
    lo_x, hi_x = side / 2 + 4, PREVIEW[0] - side / 2 - 4
    lo_y, hi_y = side / 2 + 4, PREVIEW[1] - side / 2 - 4
    cx = rng.uniform(lo_x, hi_x) if cx is None else min(max(cx, lo_x), hi_x)
    cy = rng.uniform(lo_y, hi_y) if cy is None else min(max(cy, lo_y), hi_y)
    return quad_from_pose(cx, cy, ppm, rot, tb, lr, MODULES)


def pose_calibrated(rng, fits):
    ref = fits[rng.randrange(len(fits))]
    ppm = ref["ppm"] * rng.uniform(0.55, 1.15)
    p = {
        "ppm": ppm,
        "rot": ref["rot"] + rng.gauss(0, 2.0),
        "tb": ref["top_bottom"] + rng.gauss(0, 0.03),
        "lr": ref["left_right"] + rng.gauss(0, 0.03),
        "blur": min(max(ref["blur"] + rng.gauss(0, 0.5), 0.0), 3.0),
        "motion": min(max(ref["motion"] + rng.uniform(-1, 1), 0.0), 4.5),
        "motion_angle": rng.uniform(0, 180),
        "dark": ref["dark"], "white": ref["white"],
        "jpeg": ref["jpeg"] if rng.random() < 0.7 else rng.choice(JPEGS),
        "noise": rng.uniform(0, 1.5),
    }
    p["quad"] = place(rng, ppm, p["rot"], p["tb"], p["lr"],
                      ref["cx"] + rng.uniform(-30, 30), ref["cy"] + rng.uniform(-30, 30))
    return p


def pose_uniform(rng, wide=False):
    ppm = rng.uniform(1.6, 5.6)
    rot = rng.uniform(-30, 30) if wide else rng.uniform(-8, 8)
    k = (0.8, 1.3) if wide else (0.85, 1.25)
    white = rng.uniform(180, 440) if wide else rng.uniform(255, 440)
    p = {
        "ppm": ppm, "rot": rot, "tb": rng.uniform(*k), "lr": rng.uniform(*k),
        "blur": rng.uniform(0, 3.0), "motion": rng.uniform(0, 4.0),
        "motion_angle": rng.uniform(0, 180), "dark": rng.uniform(10, 70), "white": white,
        "jpeg": rng.choice(JPEGS), "noise": rng.uniform(0, 2.0),
    }
    p["quad"] = place(rng, ppm, rot, p["tb"], p["lr"])
    return p


def draw(p, grid, seed, sharp=False):
    if sharp:
        return render(grid, p["quad"], 0.0, p["dark"], 255.0, 0.0, white=min(p["white"], 360.0))
    light = min(p["white"], 255.0)
    return render(grid, p["quad"], p["blur"], p["dark"], light, p["noise"],
                  np.random.default_rng(seed), white=p["white"], jpeg=p["jpeg"],
                  motion=p["motion"], motion_angle=p["motion_angle"])


def quad_box(quad):
    q = np.asarray(quad)
    x0 = int(np.floor(q[:, 0].min()))
    y0 = int(np.floor(q[:, 1].min()))
    x1 = int(np.ceil(q[:, 0].max())) + 1
    y1 = int(np.ceil(q[:, 1].max())) + 1
    return (x0, y0, x1, y1)


def crop_sample(image, box, quad):
    crop, box = crop_box(image, box)
    return to_128(crop), quad_into_crop(quad, box), box, crop


class Store:
    def __init__(self, name, size):
        self.name = name
        self.size = size
        self.lr, self.grid, self.quad, self.meta = [], [], [], []

    def full(self):
        return len(self.lr) >= self.size

    def add(self, lr, grid, quad256, meta):
        if self.full():
            return
        self.lr.append(lr)
        self.grid.append(grid)
        self.quad.append(np.asarray(quad256, np.float32))
        self.meta.append(meta)

    def save(self, tried, seconds):
        DATA.mkdir(parents=True, exist_ok=True)
        keys = ["ppm", "blur", "motion", "rot", "tb", "lr_k", "dark", "white", "jpeg", "side",
                "direct", "grid_ok"]
        np.savez_compressed(
            DATA / (self.name + ".npz"),
            lr=np.stack(self.lr).astype(np.uint8), grid=np.stack(self.grid).astype(np.uint8),
            quad=np.stack(self.quad).astype(np.float32),
            **{k: np.array([m.get(k, -1) for m in self.meta], np.float32) for k in keys})
        stats = {"name": self.name, "size": len(self.lr), "tried": tried,
                 "accept": len(self.lr) / max(tried, 1), "seconds": round(seconds, 1)}
        for k in ("ppm", "blur", "motion", "side"):
            v = np.array([m.get(k, np.nan) for m in self.meta], np.float64)
            stats[k] = [round(float(np.nanpercentile(v, q)), 2) for q in (5, 50, 95)]
        stats["direct"] = float(np.mean([m.get("direct", 0) for m in self.meta]))
        stats["grid_ok"] = float(np.mean([m.get("grid_ok", 0) for m in self.meta]))
        return stats


def meta_of(p, box, direct, grid_ok):
    return {"ppm": p["ppm"], "blur": p["blur"], "motion": p["motion"], "rot": p["rot"],
            "tb": p["tb"], "lr_k": p["lr"], "dark": p["dark"], "white": p["white"],
            "jpeg": p["jpeg"], "side": max(box[2] - box[0], box[3] - box[1]),
            "direct": int(direct), "grid_ok": int(grid_ok)}


def build_random(name):
    rng = random.Random(SEED[name])
    store = Store(name, SIZE[name])
    a = BORDER * OUT / (MODULES + 2 * BORDER)
    b = (BORDER + MODULES) * OUT / (MODULES + 2 * BORDER)
    while not store.full():
        _payload, grid = random_grid(rng)
        if rng.random() < 0.25:
            hr = sharp_256(grid)
            lr = cv2.resize(hr, (128, 128), interpolation=cv2.INTER_NEAREST)
            pix = OUT // grid.shape[0]
            off = (OUT - pix * grid.shape[0]) // 2
            qa, qb = off + BORDER * pix, off + (BORDER + MODULES) * pix
            meta = {"ppm": 128.0 / grid.shape[0], "blur": 0.0}
        else:
            ppm = rng.uniform(1.0, 3.0)
            blur = rng.uniform(0.0, 1.0)
            lr = degraded_128(grid, ppm, blur, 0.0, 0.0)
            qa, qb = a, b
            meta = {"ppm": ppm, "blur": blur}
        quad = np.array([[qa, qa], [qb, qa], [qb, qb], [qa, qb]], np.float64)
        store.add(lr, grid, quad, meta)
    return store, len(store.lr)


def build_turntable(name, fits):
    rng = random.Random(SEED[name])
    store = Store(name, SIZE[name])
    folder = TMP / name
    folder.mkdir(parents=True, exist_ok=True)
    tried = 0
    seen = set()
    while not store.full():
        batch = []
        for i in range(CHUNK):
            payload, grid = random_grid(rng)
            if name in ("hard", "hard_test"):
                p = pose_calibrated(rng, fits)
            else:
                p = pose_uniform(rng, wide=(name == "patent"))
            img = draw(p, grid, tried + i)
            path = folder / ("c%03d.pgm" % i)
            write_pgm(path, img)
            batch.append((payload, grid, p, path))
        tried += len(batch)
        hits = zxing_many([b[3] for b in batch])
        jobs = []
        for (payload, grid, p, path), hit in zip(batch, hits):
            direct = hit["text"] == payload
            if name in ("hard", "hard_test"):
                if not hit["loc"] or direct:
                    continue
            elif name == "patent":
                if not direct:
                    continue
            image = read_gray(path)
            box = hit["box"] if hit["loc"] else quad_box(p["quad"])
            lr, quad256, box, crop = crop_sample(image, box, p["quad"])
            if name == "patent":
                angle_ok = abs(p["rot"]) <= 25 and 0.85 <= p["tb"] <= 1.2 and 0.85 <= p["lr"] <= 1.2
                light = float(crop.mean())
                if not (angle_ok and 60 <= light <= 220):
                    continue
                cell = (round(p["rot"]), round(p["tb"] * 40), round(p["lr"] * 40),
                        round(light / 8), round(p["ppm"] * 4))
                if cell in seen:
                    continue
                seen.add(cell)
            jobs.append((payload, grid, p, lr, quad256, box, crop, direct))
        gpaths = []
        spaths = []
        for j, (payload, grid, p, lr, quad256, box, crop, direct) in enumerate(jobs):
            gp = folder / ("g%03d.pgm" % j)
            write_pgm(gp, grid_image(crop))
            gpaths.append(gp)
            if name in ("hard", "hard_test"):
                sp = folder / ("s%03d.pgm" % j)
                write_pgm(sp, draw(p, grid, 0, sharp=True))
                spaths.append(sp)
        ghits = zxing_many(gpaths) if gpaths else []
        shits = zxing_many(spaths) if spaths else []
        for j, (payload, grid, p, lr, quad256, box, crop, direct) in enumerate(jobs):
            grid_ok = ghits[j]["text"] == payload
            if name in ("hard", "hard_test"):
                if grid_ok or shits[j]["text"] != payload:
                    continue
            store.add(lr, grid, quad256, meta_of(p, box, direct, grid_ok))
        print("%s tried %d kept %d" % (name, tried, len(store.lr)), flush=True)
    return store, tried


def main():
    names = sys.argv[1:] or ["hard", "random", "uniform", "patent", "hard_test"]
    fits = good_fits()
    log = RESULTS / "data_stats.json"
    all_stats = json.loads(log.read_text(encoding="utf-8")) if log.is_file() else {}
    for name in names:
        t0 = time.time()
        if name == "random":
            store, tried = build_random(name)
        else:
            store, tried = build_turntable(name, fits)
        stats = store.save(tried, time.time() - t0)
        all_stats[name] = stats
        print(json.dumps(stats, ensure_ascii=False), flush=True)
        log.write_text(json.dumps(all_stats, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
