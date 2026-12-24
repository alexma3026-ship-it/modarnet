"""BarBeR crops in the Mosaic-SR test protocol, without TensorFlow.

Reads Annotations/ plus dataset images. Keeps QR only.
Same filters as buildTFDataset/create_dataset.py (ppe >= 3, contrast, Laplacian).
Same 4-fold split (sha256 of the file name). Test inputs are the 7 fixed
ppe levels 1.0 .. 1.6, 134x134, contrast-stretched, no noise. The width-crop
branch matches the official resize(), including its H_new check.

Writes calc17/data/fold{k}_test.npz and results/data_stats.md.
"""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

TYPES = {"QR"}
PPE_LEVELS = [1.0 + i / 10 for i in range(7)]
WINDOW = 134
K_FOLDS = 4
PPE_MIN = 3.0
CONTRAST_MIN = 30
PAD_MODULES = 40


def find_roots(barber):
    ann = next(barber.rglob("Annotations"), None)
    if ann is None:
        raise SystemExit("no Annotations/ under %s" % barber)
    images = ann.parent / "dataset" / "images"
    if not images.is_dir():
        images = next(p for p in barber.rglob("images") if p.is_dir())
    return ann, images


def percentile(img, polygon, p_value):
    if polygon is not None:
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(mask, [np.int32(polygon)], 1)
    else:
        mask = None
    hist = cv2.calcHist([img], [0], mask, [256], [0, 256])
    num = float(hist.sum())
    if num <= 0:
        return 0
    integral = cv2.integral(hist)[1:, 1] / num
    return int(np.argmax(integral >= p_value / 100.0))


def roi_of(region):
    shape = region.get("shape_attributes") or {}
    if shape.get("name") == "polygon":
        xs = shape.get("all_points_x") or []
        ys = shape.get("all_points_y") or []
    elif shape.get("name") == "rect":
        x, y = shape.get("x"), shape.get("y")
        w, h = shape.get("width"), shape.get("height")
        xs = [x, x + w, x + w, x]
        ys = [y, y, y + h, y + h]
    else:
        return None
    if len(xs) < 4:
        return None
    return np.stack([np.array(xs, np.float64), np.array(ys, np.float64)], 1)


def polygon_area(points):
    x, y = points[:, 0], points[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def ppe_of(region, polygon):
    attr = region.get("region_attributes") or {}
    if "PPE_x" in attr:
        rows = float(attr.get("Rows") or 0)
        cols = float(attr.get("Cols") or 0)
        if rows <= 0 or cols <= 0:
            return None
        return float(np.sqrt(polygon_area(polygon) / ((rows + 2) * (cols + 2))))
    if attr.get("Type") not in TYPES:
        return None
    if str(attr.get("PPE", "-1")) == "-1":
        return None
    return float(attr["PPE"])


def text_of(attr):
    for key in ("Text", "Value", "Content", "String", "Encoded", "Data"):
        val = attr.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def load_annotations(ann_dir):
    out = {}
    for path in sorted(ann_dir.rglob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data.get("_via_img_metadata") or {}
        for item in meta.values():
            name = item.get("filename")
            regions = []
            for region in item.get("regions") or []:
                polygon = roi_of(region)
                if polygon is None:
                    continue
                ppe = ppe_of(region, polygon)
                if ppe is None:
                    continue
                attr = region.get("region_attributes") or {}
                regions.append({"polygon": polygon, "ppe": ppe,
                                "type": attr.get("Type", ""), "text": text_of(attr)})
            if name:
                out.setdefault(name, []).extend(regions)
    return out


def fold_of(name):
    """Official split: val is the top quarter of sha256(name), shifted per fold."""
    digest = int(hashlib.sha256(name.encode("utf-8")).hexdigest(), 16)
    base = digest % 10 ** 6
    folds = []
    for k in range(K_FOLDS):
        code = int((base + (10 ** 6) * (k / K_FOLDS)) % 10 ** 6)
        folds.append(0 if code < 0.75 * 10 ** 6 else 1)
    return folds


def accept_crop(img, regions, index):
    polygon = regions[index]["polygon"]
    ppe = float(regions[index]["ppe"])
    if ppe < PPE_MIN:
        return None
    lo = percentile(img, polygon, 5)
    hi = percentile(img, polygon, 90)
    if hi - lo < CONTRAST_MIN:
        return None
    temp = img.copy()
    for j, other in enumerate(regions):
        if j == index:
            continue
        small = other["polygon"]
        center = small.mean(axis=0)
        small = np.int32((small - center) * 0.9 + center)
        cv2.fillPoly(temp, [small], color=int(temp.mean()))
    center = polygon.mean(axis=0)
    radius = float(np.max(np.linalg.norm(polygon - center, axis=1)))
    pad = PAD_MODULES * ppe
    x0 = int(center[0] - radius - pad)
    x1 = int(center[0] + radius + pad)
    y0 = int(center[1] - radius - pad)
    y1 = int(center[1] + radius + pad)
    h, w = temp.shape
    pad_top, pad_left = max(0, -y0), max(0, -x0)
    temp = np.pad(temp, ((pad_top, max(0, y1 - h)), (pad_left, max(0, x1 - w))), mode="edge")
    x0 += pad_left
    x1 += pad_left
    y0 += pad_top
    y1 += pad_top
    crop = temp[y0:y1, x0:x1]
    poly = polygon - np.array([x0, y0]) + np.array([pad_left, pad_top])
    if ppe > 6.0:
        scale = 6.0 / ppe
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
                          interpolation=cv2.INTER_AREA)
        poly = poly * scale
        ppe = 6.0
    mask = np.zeros(crop.shape, np.float32)
    cv2.fillPoly(mask, [np.int32(poly)], 1, lineType=cv2.LINE_AA)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    lap = cv2.Laplacian(crop, cv2.CV_64F, ksize=3)
    inside = lap[mask > 0.5]
    if inside.size == 0 or inside.std() * ppe < 100:
        return None
    return crop, ppe, poly


def resize_level(crop, ppe, target, window):
    """Official test resize, including the H_new check on the width branch."""
    h, w = crop.shape
    h_new = int(np.round(h * target / ppe))
    w_new = int(np.round(w * target / ppe))
    img = cv2.resize(crop, (max(1, w_new), max(1, h_new)), interpolation=cv2.INTER_AREA)
    h_new, w_new = img.shape
    if h_new < window:
        pad1 = (window - h_new) // 2
        img = np.pad(img, ((pad1, window - h_new - pad1), (0, 0)), mode="edge")
    elif h_new > window:
        pad1 = (h_new - window) // 2
        img = img[pad1:pad1 + window]
    if w_new < window:
        pad1 = (window - w_new) // 2
        img = np.pad(img, ((0, 0), (pad1, window - w_new - pad1)), mode="edge")
    elif h_new > window:
        pad1 = (w_new - window) // 2
        img = img[:, pad1:pad1 + window]
    img = img[:window, :window]
    if img.shape != (window, window):
        img = cv2.resize(img, (window, window), interpolation=cv2.INTER_AREA)
    return img


def stretch(img):
    lo = percentile(img, None, 1)
    hi = percentile(img, None, 98)
    out = (img.astype(np.float32) - lo) / (hi - lo + 1e-10)
    return np.clip(out, 0, 1)


def main():
    flags = [a for a in sys.argv[1:] if a.startswith("-")]
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    train_only = "--train" in flags
    train_fold = 0
    for flag in flags:
        if flag.startswith("--fold="):
            train_fold = int(flag.split("=", 1)[1])
    barber = Path(args[0]) if args else Path(r"D:\project\papers\bigpaper\qr_research\ext\barber")
    ann, images = find_roots(barber)
    print("annotations", ann, "images", images, flush=True)
    table = load_annotations(ann)
    print("annotated files", len(table), flush=True)
    by_name = {p.name: p for p in images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}}
    folds = {k: {"ld": [], "ppe": [], "type": [], "name": [], "text": []} for k in range(K_FOLDS)}
    seen = {k: 0 for k in range(K_FOLDS)}
    train = {"crop": [], "ppe": [], "name": [], "poly": []}
    for name, regions in table.items():
        path = by_name.get(name)
        if path is None:
            continue
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        which = fold_of(name)
        for index, region in enumerate(regions):
            if region["type"] not in TYPES:
                continue
            got = accept_crop(img, regions, index)
            if got is None:
                continue
            crop, ppe, poly = got
            if train_only and which[train_fold] == 0:
                train["crop"].append(np.ascontiguousarray(crop))
                train["ppe"].append(ppe)
                train["name"].append(name)
                train["poly"].append(np.ascontiguousarray(poly, dtype=np.float32))
            if train_only:
                if len(train["crop"]) and len(train["crop"]) % 200 == 0:
                    print("train", len(train["crop"]), flush=True)
                continue
            for k, is_val in enumerate(which):
                if not is_val:
                    continue
                seen[k] += 1
                blurred = cv2.GaussianBlur(crop, (3, 3), 0)
                for target in PPE_LEVELS:
                    low = resize_level(blurred, ppe, target, WINDOW)
                    folds[k]["ld"].append((stretch(low) * 255).round().astype(np.uint8))
                    folds[k]["ppe"].append(target)
                    folds[k]["type"].append(region["type"])
                    folds[k]["name"].append(name)
                    folds[k]["text"].append(region["text"])
        if sum(seen.values()) and sum(seen.values()) % 200 == 0:
            print("kept", seen, flush=True)
    out = ROOT / "data"
    out.mkdir(parents=True, exist_ok=True)
    if train_only:
        np.savez_compressed(
            out / ("fold%d_train.npz" % train_fold),
            crop=np.array(train["crop"], dtype=object),
            ppe=np.array(train["ppe"], np.float32),
            name=np.array(train["name"]),
            poly=np.array(train["poly"], dtype=object))
        print("train crops", len(train["crop"]), "fold", train_fold, flush=True)
        return
    lines = ["# BarBeR 测试裁块", "", "只计 QR。每格像素 1.0 到 1.6 共 7 档，134 输入。只计验证折。", "",
             "| 折 | QR 裁块 |", "| --- | --- |"]
    for k in range(K_FOLDS):
        f = folds[k]
        if not f["ld"]:
            print("fold", k, "empty", flush=True)
            continue
        np.savez_compressed(
            out / ("fold%d_test.npz" % k),
            ld=np.stack(f["ld"]), ppe=np.array(f["ppe"], np.float32),
            type=np.array(f["type"]), name=np.array(f["name"]), text=np.array(f["text"]))
        types, counts = np.unique(f["type"], return_counts=True)
        count = dict(zip(types.tolist(), counts.tolist()))
        lines.append("| %d | %d |" % (k, count.get("QR", 0)))
        print("fold", k, "crops", len(f["ld"]), count, flush=True)
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "data_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
