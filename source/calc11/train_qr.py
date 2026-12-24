"""Train the photo ESPCN architecture on generated QR codes.

The sharp target is the same code in the same place as the input.
No unmatched shift. A fixed set is decoded with zxing each epoch, and the
weights that read the most codes are kept. The photo checkpoint is not touched.
"""
import os
import random
import string
import subprocess
from pathlib import Path

import cv2
import numpy as np
import qrcode
import torch
import torch.nn as nn
from qrcode.constants import ERROR_CORRECT_H, ERROR_CORRECT_M

ROOT = Path(__file__).resolve().parent
CKPT = ROOT / "qr_espcn_x2.pt"
SCALE = 2
CHANNELS = 16
EPOCHS = 30
BATCH = 16
STEPS = 200
LR = 1e-4
NET = 128
NET_OUT = 256
ECCS = [ERROR_CORRECT_M, ERROR_CORRECT_H]
ALPHABET = string.ascii_uppercase + string.digits


class ESPCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, CHANNELS, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(CHANNELS, CHANNELS, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(CHANNELS, 3 * SCALE * SCALE, 3, padding=1),
            nn.PixelShuffle(SCALE),
        )

    def forward(self, x):
        return self.body(x)


def random_payload(rng):
    length = rng.randint(8, 12)
    return "".join(rng.choice(ALPHABET) for _ in range(length))


def module_grid(payload, ecc):
    qr = qrcode.QRCode(error_correction=ecc, box_size=1, border=4)
    qr.add_data(payload)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white").convert("L")
    return np.asarray(img, dtype=np.uint8)


def sharp_256(grid):
    modules = grid.shape[0]
    pix = max(NET_OUT // modules, 1)
    side = modules * pix
    sharp = cv2.resize(grid, (side, side), interpolation=cv2.INTER_NEAREST)
    canvas = np.full((NET_OUT, NET_OUT), 255, np.uint8)
    y = (NET_OUT - side) // 2
    x = (NET_OUT - side) // 2
    if side <= NET_OUT:
        canvas[y : y + side, x : x + side] = sharp
        return canvas
    return cv2.resize(sharp, (NET_OUT, NET_OUT), interpolation=cv2.INTER_NEAREST)


def degraded_128(grid, ppm, blur, shift_x, shift_y):
    modules = grid.shape[0]
    side = max(int(round(modules * ppm)), 1)
    small = cv2.resize(grid, (side, side), interpolation=cv2.INTER_AREA)
    if blur > 0:
        small = cv2.GaussianBlur(small, (0, 0), blur)
    matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    shifted = cv2.warpAffine(
        small,
        matrix,
        (side, side),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return cv2.resize(shifted, (NET, NET), interpolation=cv2.INTER_LINEAR)


def to_tensor(gray):
    rgb = np.stack([gray, gray, gray], axis=0).astype(np.float32) / 255.0
    return torch.from_numpy(rgb)


def sample_pair(rng):
    payload = random_payload(rng)
    ecc = ECCS[rng.randrange(2)]
    grid = module_grid(payload, ecc)
    if rng.random() < 0.25:
        hr = sharp_256(grid)
        lr = cv2.resize(hr, (NET, NET), interpolation=cv2.INTER_NEAREST)
        return to_tensor(lr), to_tensor(hr)
    ppm = rng.uniform(1.0, 3.0)
    blur = rng.uniform(0.0, 1.0)
    lr = degraded_128(grid, ppm, blur, 0.0, 0.0)
    hr = cv2.resize(grid, (NET_OUT, NET_OUT), interpolation=cv2.INTER_NEAREST)
    return to_tensor(lr), to_tensor(hr)


def build_val():
    rng = random.Random(99)
    cases = []

    def add(payload, gray):
        cases.append((payload, gray))

    for ecc in ECCS:
        grid = module_grid("RK3568-QR-01", ecc)
        sharp = sharp_256(grid)
        add("RK3568-QR-01", cv2.resize(sharp, (NET, NET), interpolation=cv2.INTER_NEAREST))
        for ppm in (1.5, 2.0, 3.0):
            for blur in (0.0, 0.5, 1.0):
                add("RK3568-QR-01", degraded_128(grid, ppm, blur, 0.0, 0.0))
    for i in range(4):
        payload = random_payload(rng)
        ecc = ECCS[i % 2]
        grid = module_grid(payload, ecc)
        sharp = sharp_256(grid)
        add(payload, cv2.resize(sharp, (NET, NET), interpolation=cv2.INTER_NEAREST))
        add(payload, degraded_128(grid, 2.0, 0.0, 0.0, 0.0))
    return cases


def count_decoded(model, cases):
    folder = ROOT / "val_decode"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, (payload, gray) in enumerate(cases):
        batch = to_tensor(gray).unsqueeze(0)
        with torch.no_grad():
            pred = model(batch).clamp(0, 1)
        image = (pred[0, 0].numpy() * 255.0).round().astype("uint8")
        path = folder / ("v%d.pgm" % i)
        with path.open("wb") as f:
            f.write(("P5\n%d %d\n255\n" % (NET_OUT, NET_OUT)).encode("ascii"))
            f.write(image.tobytes())
        paths.append(path)
    proc = subprocess.run(
        [str(ROOT.parent / "calc9" / "qr_pipe_pc"), "--one", *[str(p) for p in paths]],
        check=True,
        capture_output=True,
        text=True,
    )
    texts = {}
    for line in proc.stdout.splitlines():
        if not line.startswith("QR "):
            continue
        name = None
        text = ""
        for part in line.split():
            if part.startswith("text="):
                got = part.split("=", 1)[1]
                text = "" if got == "-" else got
            elif part.startswith(("loc=", "ok=", "us=", "box=")):
                continue
            elif name is None and part != "QR":
                name = Path(part).name
        if name:
            texts[name] = text
    ok = 0
    for i, (payload, _) in enumerate(cases):
        if texts.get("v%d.pgm" % i, "") == payload:
            ok += 1
    return ok


def sample_batch(rng):
    lrs = []
    hrs = []
    for _ in range(BATCH):
        lr, hr = sample_pair(rng)
        lrs.append(lr)
        hrs.append(hr)
    return torch.stack(lrs), torch.stack(hrs)


def main():
    rng = random.Random(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model = ESPCN()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.L1Loss()
    val_cases = build_val()
    best_ok = -1
    best_loss = 1e9
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for _ in range(STEPS):
            lr, hr = sample_batch(rng)
            opt.zero_grad(set_to_none=True)
            pred = model(lr)
            loss = loss_fn(pred, hr)
            loss.backward()
            opt.step()
            total += loss.item()
        mean = total / STEPS
        model.eval()
        ok = count_decoded(model, val_cases)
        print("epoch %d loss %.4f decoded %d/%d" % (epoch, mean, ok, len(val_cases)), flush=True)
        if ok > best_ok or (ok == best_ok and mean < best_loss):
            best_ok = ok
            best_loss = mean
            torch.save(model.state_dict(), CKPT)
            print("saved", CKPT, flush=True)
    print("best_decoded %d/%d loss %.4f" % (best_ok, len(val_cases), best_loss), flush=True)


if __name__ == "__main__":
    main()
