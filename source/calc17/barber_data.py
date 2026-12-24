"""BarBeR training pairs in the Mosaic-SR augmentation order.

Rotation, then a 3x3 blur for the low-resolution image, then the official
resize (the width crop still checks the height), then a 1-98 percentile
stretch taken from the low-resolution image and applied to both.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import barber_crops as crops  # noqa: E402

WINDOW = 96


def fit_window(img, window):
    """Same pad and crop as barber_crops.resize_level, including its width check."""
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


def resize_hd(crop, ppe, target, window):
    h, w = crop.shape
    h_new = int(np.round(h * target / ppe)) * 2
    w_new = int(np.round(w * target / ppe)) * 2
    img = cv2.resize(crop, (max(1, w_new), max(1, h_new)), interpolation=cv2.INTER_AREA)
    return fit_window(img, window * 2)


def rotate(img, angle):
    h, w = img.shape
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def make_pair(crop, ppe, target, window, angle=None):
    img = crop if angle is None else rotate(crop, angle)
    hd = img
    ld = cv2.GaussianBlur(img, (3, 3), 0)
    ld_r = crops.resize_level(ld, ppe, target, window)
    hd_r = resize_hd(hd, ppe, target, window)
    lo = crops.percentile(ld_r, None, 1)
    hi = crops.percentile(ld_r, None, 98)
    scale = hi - lo + 1e-10

    def stretch(image):
        out = (image.astype(np.float32) - lo) / scale
        return np.clip(out, 0, 1).astype(np.float32)

    return stretch(ld_r), stretch(hd_r)


def test_levels(crop, ppe, window=crops.WINDOW):
    """The stored test crops: blur, fixed levels, no rotation, uint8."""
    blurred = cv2.GaussianBlur(crop, (3, 3), 0)
    out = []
    for target in crops.PPE_LEVELS:
        low = crops.resize_level(blurred, ppe, target, window)
        out.append((crops.stretch(low) * 255).round().astype(np.uint8))
    return out


def check_against_test(limit=0):
    """Regenerate fold-0 validation QR levels and compare to fold0_test.npz."""
    barber = Path(r"D:\project\papers\bigpaper\qr_research\ext\barber")
    ann, images = crops.find_roots(barber)
    table = crops.load_annotations(ann)
    by_name = {p.name: p for p in images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}}
    stored = np.load(ROOT / "data" / "fold0_test.npz")
    keep = stored["type"] == "QR"
    want_name = stored["name"][keep]
    want_ld = stored["ld"][keep]
    cursor = 0
    worst = 0
    compared = 0
    for name, regions in table.items():
        which = crops.fold_of(name)
        if which[0] == 0:
            continue
        path = by_name.get(name)
        if path is None:
            continue
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        for index, region in enumerate(regions):
            if region["type"] not in crops.TYPES:
                continue
            got = crops.accept_crop(img, regions, index)
            if got is None:
                continue
            crop, ppe, _poly = got
            levels = test_levels(crop, ppe)
            for level in levels:
                if cursor >= len(want_ld):
                    raise SystemExit("regenerated more QR crops than the npz")
                if want_name[cursor] != name:
                    raise SystemExit("order mismatch at %d: %s vs %s" % (cursor, name, want_name[cursor]))
                diff = int(np.abs(level.astype(np.int16) - want_ld[cursor].astype(np.int16)).max())
                worst = max(worst, diff)
                cursor += 1
                compared += 1
            if limit and compared >= limit:
                break
        if limit and compared >= limit:
            break
    print("compared", compared, "cursor", cursor, "of", len(want_ld), "worst", worst, flush=True)
    if not limit and cursor != len(want_ld):
        raise SystemExit("count mismatch %d vs %d" % (cursor, len(want_ld)))
    if worst > 0:
        raise SystemExit("pixels differ, worst %d" % worst)
    print("test crops match", flush=True)


class BarberTrain:
    """Torch dataset. Imported lazily so the self-check does not need torch."""

    def __init__(self, path=None, window=WINDOW, gain=0.0):
        path = Path(path) if path else ROOT / "data" / "fold0_train.npz"
        data = np.load(path, allow_pickle=True)
        self.crop = list(data["crop"])
        self.ppe = np.array(data["ppe"], np.float32)
        self.window = window
        # Same dim-screen aug as calc16: with this probability, scale then add.
        self.gain = gain

    def __len__(self):
        return len(self.ppe)

    def __getitem__(self, index):
        import random
        angle = random.uniform(0, 360)
        target = random.uniform(1.0, 1.6)
        ld, hd = make_pair(self.crop[index], float(self.ppe[index]), target, self.window, angle)
        if self.gain and random.random() < self.gain:
            ld = np.clip(ld * random.uniform(0.25, 1.0) + random.uniform(0, 20) / 255.0, 0, 1)
            ld = ld.astype(np.float32)
        import torch
        return (torch.from_numpy(np.ascontiguousarray(ld)).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(hd)).unsqueeze(0))


if __name__ == "__main__":
    check_against_test()
