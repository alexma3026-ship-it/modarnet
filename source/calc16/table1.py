"""Table 1: every network in the slot, both rulers, real and synthetic sets.

Usage: python table1.py [entry ...]     (default: all entries with weights)

Real frames: v003 (calibration and model choice), v002 (test), calc10
(synthetic, 90 frames). Counted on grid-fail frames, as in evalkit. The
synthetic hard test set (600 crops, zxing only) is split by box side.
Results are cached per entry in results/table1/<entry>.json.
"""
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
import torch  # noqa: E402

import evalkit  # noqa: E402
import nets  # noqa: E402
import slot  # noqa: E402
from common import bilinear_256, read_gray, write_pgm, wsl_path, zxing_many  # noqa: E402
from qrdata import load  # noqa: E402

OUT = ROOT / "results" / "table1"
CKPT = ROOT / "ckpt"
WECHAT = REPO / "calc15" / "wechat_models"

# entry -> (net name, checkpoint tag or None)
ENTRIES = {
    "bilinear": ("bilinear", None),
    "bicubic": ("bicubic", None),
    "calc11_espcn": ("calc11", None),
    "wechat_sr": ("wechat_sr", None),
    "srcnn": ("srcnn", "srcnn_hard"),
    "fsrcnn": ("fsrcnn", "fsrcnn_hard"),
    "espcn": ("espcn", "espcn_hard"),
    "edsr": ("edsr", "edsr_hard"),
    "imdn_rtc": ("imdn_rtc", "imdn_rtc_hard"),
    "ecbsr": ("ecbsr", "ecbsr_hard"),
    "esr": ("esr", "esr_hard"),
    "qrcnn": ("qrcnn", "qrcnn_hard"),
    "tanaka": ("tanaka", "tanaka_hard"),
    "mosaic": ("mosaic", "mosaic_hard"),
    "lrsrn": ("lrsrn", "lrsrn_hard"),
    "lenet_pre": ("lenet_pre", None),
    "lenet_pre4": ("lenet_pre4", None),
    "lenet": ("lenet", "lenet_hard"),
    "modcls": ("modcls", "modcls_hard"),
    "ours_l1_nocond": ("ours_l1_nocond", "ours_l1_nocond_hard"),
    "ours_l1_nocontext": ("ours_l1_nocontext", "ours_l1_nocontext_hard"),
    "ours_l1_nocond_gain_synthsel": ("ours_l1_nocond", "ours_l1_nocond_gain_synthsel"),
    "ours_nocond": ("ours_nocond", "ours_nocond_hard"),
    "ours": ("ours", "ours_hard"),
    "ours_qat": ("ours_qat", "ours_qat_hard"),
    "ours_gain": ("ours", "ours_gain_hard"),
    "ours_l1_nocond_gain": ("ours_l1_nocond", "ours_l1_nocond_gain_hard"),
    "ours_l1_nocond_gain_qat": ("ours_l1_nocond_qat", "ours_l1_nocond_gain_qat_hard"),
    "ecbsr_gain": ("ecbsr", "ecbsr_gain_hard"),
    "lrsrn_gain": ("lrsrn", "lrsrn_gain_hard"),
    "espcn_gain": ("espcn", "espcn_gain_hard"),
}
SIDE_BINS = ((0, 60, "40-60"), (60, 100, "60-100"), (100, 10_000, "100+"))


def wechat_sr_fn():
    net = cv2.dnn.readNetFromCaffe(str(WECHAT / "sr.prototxt"), str(WECHAT / "sr.caffemodel"))

    def run(gray128, side=None):
        blob = cv2.dnn.blobFromImage(gray128, 1.0 / 255, (128, 128), 0, False, False)
        net.setInput(blob)
        out = net.forward()[0, 0]
        return np.clip(out * 255.0, 0, 255).round().astype(np.uint8)
    return run


def load_entry(entry, tag_override=None):
    net, tag = ENTRIES[entry] if entry in ENTRIES else (entry.split("@")[0], entry.split("@")[1])
    tag = tag_override or tag
    if net == "bilinear":
        return None, (lambda g, side=None: bilinear_256(g))
    if net == "wechat_sr":
        return None, wechat_sr_fn()
    model = nets.build(net)
    if tag:
        path = CKPT / (tag + ".pt")
        if not path.is_file():
            return None, None
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model, slot.restore_fn(net, model)


def synth_scores(name, fn, soft=None):
    d = load("hard_test")
    texts = slot.synth_payloads()
    folder = ROOT / "tmp" / "table1" / name
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, g in enumerate(d["lr"]):
        p = folder / ("s_%04d.pgm" % i)
        write_pgm(p, fn(g, float(d["side"][i])))
        paths.append(p)
    hits = zxing_many(paths)
    zx = [int(h["text"] == t and t != "") for h, t in zip(hits, texts)]
    soft_ok = list(zx)
    if soft is not None:
        for i, ok in enumerate(zx):
            if not ok and texts[i]:
                text, _f, _found = soft(d["lr"][i], float(d["side"][i]))
                soft_ok[i] = int(text == texts[i])
    rows = []
    for i in range(len(zx)):
        side = float(d["side"][i])
        b = next(n for lo, hi, n in SIDE_BINS if lo <= side < hi)
        rows.append({"bin": b, "zx": zx[i], "soft": soft_ok[i], "valid": int(texts[i] != "")})
    return rows


def add_rect(result):
    """rect = zxing on the output, or else zxing on its rectified copy
    (c/qr_rectify.c, the code that runs on the board)."""
    import check_rect_c
    entry = result["entry"]
    texts = slot.synth_payloads()
    jobs = []
    for r in result["rows"]:
        if not r["grid"]:
            jobs.append((r, ROOT / "tmp" / "out" / entry / (r["stem"] + ".pgm"),
                         evalkit.PAYLOAD))
    for i, s in enumerate(result["synth"]):
        jobs.append((s, ROOT / "tmp" / "table1" / entry / ("s_%04d.pgm" % i), texts[i]))
    got = check_rect_c.run_c([p for _r, p, _t in jobs])
    for r, p, t in jobs:
        g = got[wsl_path(p)]
        r["rect"] = int(bool(r["zx"]) or (t != "" and g["rect"] == t))
    return result


def int8_fn(entry):
    """Look up the RKNN simulator outputs (rknn_sim.py) by input bytes."""
    inputs = np.load(ROOT / "onnx" / "eval_inputs.npz")
    outs = np.load(ROOT / "onnx" / (entry + "_int8.npz"))["out"]
    table = {img.tobytes(): out for img, out in zip(inputs["img"], outs)}
    if entry.startswith("modcls"):
        def logits(x):
            key = (x[0, 0] * 255).round().numpy().astype(np.uint8).tobytes()
            return torch.from_numpy(np.asarray(table[key], np.float32))[None, None]
        return slot.restore_fn("modcls", logits)

    def run(gray128, side=None):
        return table[np.ascontiguousarray(gray128, np.uint8).tobytes()]
    return run


def run_entry(entry):
    if entry.endswith("_int8"):
        model, fn = None, int8_fn(entry[:-5])
    else:
        model, fn = load_entry(entry)
    if fn is None:
        print(entry, "no weights, skipped", flush=True)
        return None
    rows = evalkit.score(entry, fn)
    soft = None
    if model is not None and isinstance(model, nets.ModARNet):
        soft = slot.soft_reader(model)
        for r in rows:
            r["soft"] = r["zx"]
            if not r["zx"]:
                text, _f, _found = soft(read_gray(r["crop"]), r["side"])
                r["soft"] = int(text == evalkit.PAYLOAD)
    synth = synth_scores(entry, fn, soft)
    result = add_rect({"entry": entry, "rows": rows, "synth": synth})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / (entry + ".json")).write_text(json.dumps(result), encoding="utf-8")
    return result


def routed(res):
    """Cascade: bilinear + rectify first (CPU only); the entry + rectify only
    when that fails. None if rect is missing."""
    path = OUT / "bilinear.json"
    if not path.is_file() or "rect" not in res["rows"][0]:
        return None
    base = json.loads(path.read_text(encoding="utf-8"))
    bm = {(r["set"], r["stem"]): r for r in base["rows"]}
    real = {}
    for r in res["rows"]:
        if not r["grid"]:
            real.setdefault(r["set"], []).append(int(bm[(r["set"], r["stem"])]["rect"] or r["rect"]))
    syn = [int(base["synth"][i]["rect"] or s["rect"])
           for i, s in enumerate(res["synth"]) if s["valid"]]
    return real, syn


def summary_line(res):
    cells = [res["entry"]]
    real = [r for r in res["rows"] if not r["grid"]]
    route = routed(res)
    for tag in evalkit.SETS:
        part = [r for r in real if r["set"] == tag]
        cells.append("%d / %d / %s / %s" % (
            sum(r["zx"] for r in part), sum(max(r["wx"], 0) for r in part),
            sum(r["rect"] for r in part) if "rect" in part[0] else "-",
            sum(route[0][tag]) if route else "-"))
    part = [r for r in real if r["set"] == "v002"]
    if "soft" in (part[0] if part else {}):
        cells.append("%d" % sum(r["soft"] for r in part))
    else:
        cells.append("-")
    syn = [s for s in res["synth"] if s["valid"]]
    cells.append("%d / %s / %s" % (sum(s["zx"] for s in syn),
                                   sum(s["rect"] for s in syn) if "rect" in syn[0] else "-",
                                   sum(route[1]) if route else "-"))
    for _lo, _hi, b in SIDE_BINS:
        cells.append("%d" % sum(s["zx"] for s in syn if s["bin"] == b))
    return "| " + " | ".join(cells) + " |"


def main():
    args = sys.argv[1:]
    if args and args[0] == "--rect":
        for e in args[1:] or list(ENTRIES):
            path = OUT / (e + ".json")
            if path.is_file():
                res = add_rect(json.loads(path.read_text(encoding="utf-8")))
                path.write_text(json.dumps(res), encoding="utf-8")
                print(summary_line(res), flush=True)
        write_markdown()
        return
    entries = args or list(ENTRIES)
    for e in entries:
        res = run_entry(e)
        if res:
            print(summary_line(res), flush=True)
    write_markdown()


def write_markdown():
    rows = json.loads((evalkit.RESULTS / "frames.json").read_text(encoding="utf-8"))
    n = {t: sum(1 for r in rows if r["set"] == t and not r["grid"]) for t in evalkit.SETS}
    d = load("hard_test")
    valid = [t != "" for t in slot.synth_payloads()]
    nb = {b: sum(1 for i, s in enumerate(d["side"]) if valid[i] and lo <= s < hi)
          for lo, hi, b in SIDE_BINS}
    bench = json.loads((ROOT / "results" / "bench_nets.json").read_text(encoding="utf-8"))
    head = ("| 网络 | 003 zxing / 微信 / 拉正 / 级联 (%d) | 002 zxing / 微信 / 拉正 / 级联 (%d) | "
            "calc10 zxing / 微信 / 拉正 / 级联 (%d) | 002 软判决 | 合成难样本 zxing / 拉正 / 级联 (%d) | "
            "40-60 (%d) | 60-100 (%d) | 100+ (%d) |"
            % (n["v003"], n["v002"], n["calc10"], sum(valid), nb["40-60"], nb["60-100"],
               nb["100+"]))
    lines = ["# 表 1：网络那一格", "", head, "|" + " --- |" * 9]
    for e in [x for e in ENTRIES for x in (e, e + "_int8")]:
        path = OUT / (e + ".json")
        if path.is_file():
            lines.append(summary_line(json.loads(path.read_text(encoding="utf-8"))))
    lines += ["", "| 网络 | 参数量 | GMACs（128 输入） |", "| --- | --- | --- |"]
    for e, (net, _t) in ENTRIES.items():
        b = bench.get(net)
        if b:
            lines.append("| %s | %d | %.3f |" % (e, b["params"], b["gmacs"]))
    (ROOT / "results" / "table1.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
