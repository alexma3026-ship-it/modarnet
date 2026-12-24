"""QR-only BarBeR inputs for calc25.

Links the four test npz from calc17, copies the finished fold-0 checkpoints,
and writes fold 1-3 train npz in one pass over the images.
"""
import os
import shutil
import sys
from pathlib import Path

# Project OpenCV 4.14. The default 5.x build rejects every BarBeR crop.
sys.path.insert(0, r"C:\py\calc15")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
CALC17 = ROOT.parent / "calc17"
sys.path.insert(0, str(CALC17))

import barber_crops as crops  # noqa: E402

NETS = ("ours", "ecbsr_M4C8", "ecbsr_M4C16", "espcn")


def link_tests():
    dst_dir = ROOT / "data"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for k in range(crops.K_FOLDS):
        src = CALC17 / "data" / ("fold%d_test.npz" % k)
        dst = dst_dir / src.name
        if not src.is_file():
            raise SystemExit("missing %s" % src)
        if dst.exists():
            print("test exists", dst.name, flush=True)
            continue
        os.link(src, dst)
        print("linked", dst.name, flush=True)


def copy_fold0():
    ckpt = ROOT / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    for name in NETS:
        src = CALC17 / "ckpt" / ("%s_barber0_last.pt" % name)
        dst = ckpt / src.name
        if not src.is_file():
            raise SystemExit("missing %s" % src)
        if dst.is_file() and dst.stat().st_size == src.stat().st_size:
            print("ckpt exists", dst.name, flush=True)
            continue
        shutil.copy2(src, dst)
        print("copied", dst.name, flush=True)


def train_folds():
    """Folds 1-3 only. Fold 0 train npz stays in calc17 and is not rewritten."""
    need = []
    for k in (1, 2, 3):
        path = ROOT / "data" / ("fold%d_train.npz" % k)
        if path.is_file():
            print("train exists", path.name, flush=True)
        else:
            need.append(k)
    if not need:
        return
    barber = Path(r"D:\project\papers\bigpaper\qr_research\ext\barber")
    ann, images = crops.find_roots(barber)
    print("annotations", ann, "images", images, flush=True)
    table = crops.load_annotations(ann)
    by_name = {p.name: p for p in images.rglob("*")
               if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}}
    buckets = {k: {"crop": [], "ppe": [], "name": [], "poly": []} for k in need}
    for name, regions in table.items():
        path = by_name.get(name)
        if path is None:
            continue
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        which = crops.fold_of(name)
        for index, region in enumerate(regions):
            if region["type"] not in crops.TYPES:
                continue
            got = crops.accept_crop(img, regions, index)
            if got is None:
                continue
            crop, ppe, poly = got
            for k in need:
                if which[k] != 0:
                    continue
                buckets[k]["crop"].append(np.ascontiguousarray(crop))
                buckets[k]["ppe"].append(ppe)
                buckets[k]["name"].append(name)
                buckets[k]["poly"].append(np.ascontiguousarray(poly, dtype=np.float32))
        done = sum(len(buckets[k]["crop"]) for k in need)
        if done and done % 400 == 0:
            print("train", {k: len(buckets[k]["crop"]) for k in need}, flush=True)
    out = ROOT / "data"
    for k in need:
        bucket = buckets[k]
        np.savez_compressed(
            out / ("fold%d_train.npz" % k),
            crop=np.array(bucket["crop"], dtype=object),
            ppe=np.array(bucket["ppe"], np.float32),
            name=np.array(bucket["name"]),
            poly=np.array(bucket["poly"], dtype=object))
        print("wrote fold", k, "crops", len(bucket["crop"]), flush=True)


def main():
    link_tests()
    copy_fold0()
    train_folds()
    print("prepare done", flush=True)


if __name__ == "__main__":
    main()
