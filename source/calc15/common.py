"""Shared pieces for the PC check: zxing-cpp 2.3.0, the grid step, ESPCN."""
import os
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "calc11"))
from train_qr import ESPCN, NET, NET_OUT, to_tensor  # noqa: E402

ZXING = REPO / "calc9" / "qr_pipe_pc"
PHOTO = REPO / "train" / "espcn_x2.pt"
QR_CKPT = REPO / "calc11" / "qr_espcn_x2.pt"
PAYLOAD = "RK3568-QR-01"
LINE = re.compile(
    r"QR (\S+) loc=(\d+) ok=(\d+) us=(\d+) box=(\d+),(\d+),(\d+),(\d+) text=(.*)$"
)


def write_pgm(path, image):
    height, width = image.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(("P5\n%d %d\n255\n" % (width, height)).encode("ascii"))
        f.write(np.ascontiguousarray(image, dtype=np.uint8).tobytes())


def read_gray(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError("cannot read %s" % path)
    return image


def wsl_path(path):
    text = Path(path).resolve().as_posix()
    if len(text) >= 2 and text[1] == ":":
        return "/mnt/%s%s" % (text[0].lower(), text[2:])
    return text


def zxing_argv(paths):
    """The 2.3.0 binary is a Linux executable, so Windows goes through WSL."""
    if os.name != "nt":
        return [str(ZXING), "--one", *[str(p) for p in paths]]
    return ["wsl", "-e", wsl_path(ZXING), "--one", *[wsl_path(p) for p in paths]]


def zxing_many(paths):
    """Decode PGM files with the PC build of zxing-cpp 2.3.0. Chunked."""
    found = {}
    chunk = 40
    for start in range(0, len(paths), chunk):
        part = paths[start : start + chunk]
        proc = subprocess.run(
            zxing_argv(part),
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in proc.stdout.splitlines():
            match = LINE.match(line.strip())
            if not match:
                continue
            name, loc, ok, us, x0, y0, x1, y1, text = match.groups()
            if text == "-":
                text = ""
            found[Path(name).name] = {
                "loc": int(loc),
                "ok": int(ok),
                "us": int(us),
                "box": (int(x0), int(y0), int(x1), int(y1)),
                "text": text,
            }
        missing = [p.name for p in part if p.name not in found]
        if missing:
            raise RuntimeError("zxing missing %s" % missing[:5])
    return [found[p.name] for p in paths]


def otsu_mask(image):
    """Same threshold rule as calc9/qr_pipe.cpp: pixel > thresh becomes white."""
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    sum_all = np.dot(np.arange(256), hist)
    w_b = 0.0
    sum_b = 0.0
    best = -1.0
    thresh = 0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > best:
            best = var
            thresh = t
    out = np.where(image > thresh, 255, 0).astype(np.uint8)
    return out, int(thresh)


def grid_image(crop):
    """Nearest-neighbour x4, then Otsu. Same order as the preview side path."""
    up = np.repeat(np.repeat(crop, 4, axis=0), 4, axis=1)
    binary, _ = otsu_mask(up)
    return binary


def load_models():
    photo = ESPCN()
    photo.load_state_dict(torch.load(PHOTO, map_location="cpu", weights_only=True))
    photo.eval()
    qr = ESPCN()
    qr.load_state_dict(torch.load(QR_CKPT, map_location="cpu", weights_only=True))
    qr.eval()
    return photo, qr


def restore(model, gray128):
    batch = to_tensor(gray128).unsqueeze(0)
    with torch.no_grad():
        pred = model(batch).clamp(0, 1)
    return (pred[0, 0].numpy() * 255.0).round().astype(np.uint8)


def to_128(crop):
    return cv2.resize(crop, (NET, NET), interpolation=cv2.INTER_LINEAR)


def bilinear_256(gray128):
    return cv2.resize(gray128, (NET_OUT, NET_OUT), interpolation=cv2.INTER_LINEAR)


def crop_box(image, box):
    x0, y0, x1, y1 = box
    x0 = max(0, min(x0, image.shape[1] - 1))
    x1 = max(x0 + 1, min(x1, image.shape[1]))
    y0 = max(0, min(y0, image.shape[0] - 1))
    y1 = max(y0 + 1, min(y1, image.shape[0]))
    return image[y0:y1, x0:x1], (x0, y0, x1, y1)
