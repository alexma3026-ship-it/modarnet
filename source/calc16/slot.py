"""Put any network into the slot: 128 uint8 crop -> uint8 image for the decoder."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO / "calc15"))
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import finders  # noqa: E402
from common import PAYLOAD, read_gray, write_pgm, zxing_many  # noqa: E402
from qrdata import DATA, MODULES, OUT, load, target  # noqa: E402
from turntable2 import BORDER  # noqa: E402

TMP = ROOT / "tmp" / "slot"
SYNTH = 200
_CACHE = {}


def mean_quad():
    """Average symbol corners in the 128 crop, from the hard training set."""
    if "quad" not in _CACHE:
        q = load("hard")["quad"].mean(0)
        _CACHE["quad"] = (q + 0.5) / 2 - 0.5
    return _CACHE["quad"]


def assumed_centers():
    from turntable2 import module_centers
    return module_centers(mean_quad(), MODULES).astype(np.float32)


def draw_bits(bits):
    grid = np.full((MODULES + 2 * BORDER,) * 2, 255, np.uint8)
    grid[BORDER:-BORDER, BORDER:-BORDER] = np.where(bits, 0, 255)
    side = grid.shape[0] * 8
    img = cv2.resize(grid, (side, side), interpolation=cv2.INTER_NEAREST)
    pad = (OUT - side) // 2
    return cv2.copyMakeBorder(img, pad, OUT - side - pad, pad, OUT - side - pad,
                              cv2.BORDER_CONSTANT, value=255)


def to_input(gray128, model=None, side=None):
    x = torch.from_numpy(gray128).float().div(255).view(1, 1, 128, 128)
    if getattr(model, "cond", False):
        s = 91.0 if side is None else float(side)
        x = torch.cat([x, torch.full_like(x, s / 256.0)], 1)
    return x


def restore_fn(name, model):
    """Returns run(gray128, side=None) -> uint8 image for the decoder."""
    if name == "modcls":
        cen = torch.from_numpy(assumed_centers())[None]

        def run(gray128, side=None):
            with torch.no_grad():
                logit = model(to_input(gray128))
                g = (cen + 0.5) / 128 * 2 - 1
                v = F.grid_sample(logit, g, mode="bilinear", align_corners=False)[0, 0]
            return draw_bits(v.numpy() > 0)
        return run

    def run(gray128, side=None):
        with torch.no_grad():
            out = model(to_input(gray128, model, side))
            if isinstance(out, list):
                out = out[-1]
        return (out[0, 0].clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    return run


_DETECTOR = None


DETECT_SCALE = 1


def symbol_corners(img256, scale=None):
    """Corners of the symbol in the network output; mean crop quad if not found.
    scale > 1 runs the detector on an INTER_AREA downscale (cost on the board
    goes with pixel count)."""
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = cv2.QRCodeDetector()
    s = scale or DETECT_SCALE
    img = img256
    if s > 1:
        n = img256.shape[0] // s
        img = cv2.resize(img256, (n, n), interpolation=cv2.INTER_AREA)
    pad = 32 // s
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    ok, pts = _DETECTOR.detect(padded)
    if ok and pts is not None:
        return (pts.reshape(4, 2).astype(np.float64) - pad + 0.5) * s - 0.5, True
    return (mean_quad() + 0.5) * 2 - 0.5, False


def rectify(img, pix=10, qz=4):
    """Warp the symbol found by OpenCV's 4-corner detector to a frontal square
    (pix per module, qz-module white quiet zone). Version 1 has no alignment
    pattern, so zxing-cpp extrapolates the fourth corner; this supplies it."""
    quad, found = symbol_corners(img)
    if not found:
        return img, False
    side = (MODULES + 2 * qz) * pix
    a, b = qz * pix, (qz + MODULES) * pix
    dst = np.array([[a, a], [b, a], [b, b], [a, b]], np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    out = cv2.warpPerspective(img, m, (side, side), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return out, True


rectify_finders = finders.rectify


def soft_reader(model):
    """For nets with a logit output: sample dark probability at module centres
    found on the output, then RS decode with erasures (qrdecode)."""
    import qrdecode
    from turntable2 import module_centers

    def run(gray128, side=None, max_erase=None):
        with torch.no_grad():
            model.logits = True
            logit = model(to_input(gray128, model, side))
            model.logits = False
        white = torch.sigmoid(logit)[0, 0].numpy()
        img = (white * 255).round().astype(np.uint8)
        prob = 1.0 - white
        quad, found = symbol_corners(img)
        cen = module_centers(quad, MODULES).astype(np.float32)
        p = cv2.remap(prob.astype(np.float32), cen[..., 0], cen[..., 1], cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
        text, f = qrdecode.decode(p, max_erase=max_erase)
        return text, f, found
    return run


def synth_payloads():
    path = DATA / "hard_test_payload.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    d = load("hard_test")
    folder = TMP / "payload"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(len(d["lr"])):
        p = folder / ("t%04d.pgm" % i)
        write_pgm(p, target(d["grid"][i], d["quad"][i].astype(np.float64)))
        paths.append(p)
    texts = [h["text"] for h in zxing_many(paths)]
    path.write_text(json.dumps(texts), encoding="utf-8")
    return texts


def v003_rows():
    if "v003" not in _CACHE:
        rows = json.loads((ROOT / "results" / "frames.json").read_text(encoding="utf-8"))
        _CACHE["v003"] = [r for r in rows if r["set"] == "v003" and not r["grid"]]
    return _CACHE["v003"]


def quick_eval(name, model, tag):
    """zxing reads on the 003 grid-fail crops and SYNTH synthetic hard crops."""
    fn = restore_fn(name, model)
    folder = TMP / tag
    folder.mkdir(parents=True, exist_ok=True)
    paths, want = [], []
    for r in v003_rows():
        p = folder / ("r_%s.pgm" % r["stem"])
        write_pgm(p, fn(read_gray(r["crop"]), r["side"]))
        paths.append(p)
        want.append(PAYLOAD)
    if "synth" not in _CACHE:
        d = load("hard_test")
        _CACHE["synth"] = (d["lr"][:SYNTH], synth_payloads()[:SYNTH], d["side"][:SYNTH])
    lrs, texts, sides = _CACHE["synth"]
    for i, (g, t, s) in enumerate(zip(lrs, texts, sides)):
        p = folder / ("s_%04d.pgm" % i)
        write_pgm(p, fn(g, float(s)))
        paths.append(p)
        want.append(t)
    hits = zxing_many(paths)
    n = len(v003_rows())
    ok = [h["text"] == w and w != "" for h, w in zip(hits, want)]
    return {"v003": int(sum(ok[:n])), "synth": int(sum(ok[n:]))}
