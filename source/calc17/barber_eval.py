"""Zero-shot reads on fold 0 of the BarBeR test crops.

bicubic and bilinear are OpenCV. Other names are calc16 entries, run fully
convolutionally on the 134 input and cropped by the 3-pixel border the
Mosaic-SR test uses. A read counts when zbar returns exactly one symbol.
zbar runs in WSL, where libzbar is installed.
"""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
CALC16 = ROOT.parent / "calc16"
sys.path[:0] = [str(CALC16), r"C:\py\calc15"]
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BORDER = 3


def wsl_path(path):
    text = Path(path).resolve().as_posix()
    return "/mnt/%s%s" % (text[0].lower(), text[2:])


def up_resize(img, interpolation):
    h, w = img.shape
    up = cv2.resize(img, (w * 2, h * 2), interpolation=interpolation)
    b = BORDER * 2
    return up[b:-b, b:-b]


def zbar_read(imgs):
    """Return (hit, text). hit is 1 only when zbar finds exactly one symbol."""
    tmp = ROOT / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    src = tmp / "up.npy"
    dst = tmp / "hits.npy"
    text_dst = tmp / "zbar_text.npy"
    for path in (dst, text_dst):
        if path.exists():
            path.unlink()
    np.save(src, np.ascontiguousarray(imgs))
    proc = subprocess.run(
        ["wsl", "-e", "python3", wsl_path(ROOT / "zbar_batch.py"),
         wsl_path(src), wsl_path(dst), wsl_path(text_dst)],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    sys.stdout.write(proc.stdout)
    sys.stdout.write(proc.stderr)
    sys.stdout.flush()
    if proc.returncode != 0 or not dst.is_file() or not text_dst.is_file():
        raise SystemExit("zbar batch failed")
    return np.load(dst), np.load(text_dst, allow_pickle=True)


def zbar_hits(imgs):
    hits, _texts = zbar_read(imgs)
    return hits


def torch_stack(entry, imgs, fold=0):
    import torch
    if entry.startswith("barber:"):
        import train_barber
        name = entry.split(":", 1)[1]
        model, _opt, _sched, _kind, _when = train_barber.build(name)
        blob = torch.load(ROOT / "ckpt" / ("%s_barber%d_last.pt" % (name, fold)),
                          map_location="cpu", weights_only=False)
        model.load_state_dict(blob["model"])
    else:
        import table1
        model, _fn = table1.load_entry(entry)
        if model is None:
            return None
    model.eval()
    outs = []
    b = BORDER * 2
    step = 8
    for start in range(0, len(imgs), step):
        batch = imgs[start:start + step]
        x = torch.from_numpy(batch.astype(np.float32) / 255.0)[:, None]
        with torch.no_grad():
            out = model(x)
        if isinstance(out, (list, tuple)):
            out = out[-1]
        y = (out[:, 0].clamp(0, 1).numpy() * 255).round().astype(np.uint8)
        if y.shape[-1] > b * 2 and y.shape[-2] > b * 2:
            y = y[:, b:-b, b:-b]
        outs.append(y)
        print(entry, start + len(batch), "/", len(imgs), flush=True)
    return np.concatenate(outs, 0)


def qr_only(data):
    keep = data["type"] == "QR"
    text = data["text"][keep].astype(str) if "text" in data.files else None
    return data["ld"][keep], data["ppe"][keep], text


def zxing_read(imgs):
    """Return (hit, text). hit is 1 when zxing returns a non-empty string.

    Uses the Python binding of zxing-cpp 2.3.0. qr_pipe's --one path stores
    the text in a 128-byte buffer, so long payloads would not match the label.
    """
    import zxingcpp
    flags = np.zeros(len(imgs), np.int32)
    texts = []
    fmt = zxingcpp.BarcodeFormat.QRCode
    for i, img in enumerate(imgs):
        codes = zxingcpp.read_barcodes(
            np.ascontiguousarray(img), formats=fmt, return_errors=True)
        text = ""
        for code in codes:
            if code.valid and code.text:
                text = code.text
                break
        flags[i] = 1 if text else 0
        texts.append(text)
        if i % 400 == 0:
            print("zxing", i, int(flags[: i + 1].sum()), flush=True)
    return flags, np.array(texts, dtype=object)


def zxing_hits(imgs):
    flags, _texts = zxing_read(imgs)
    return flags


def wechat_direct(imgs):
    det = cv2.wechat_qrcode_WeChatQRCode("", "", "", "")
    out = np.zeros(len(imgs), np.int32)
    texts = []
    for i, img in enumerate(imgs):
        padded = cv2.copyMakeBorder(img, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=255)
        got, _pts = det.detectAndDecode(cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR))
        got = [t for t in got if t]
        out[i] = int(len(got) == 1)
        texts.append(got[0] if len(got) == 1 else "")
        if i % 200 == 0:
            print("wechat", i, flush=True)
    return out, np.array(texts, dtype=object)


def _wechat_empty(n):
    return np.zeros(n, np.int32), np.array([""] * n, dtype=object)


def wechat_range(src, start, stop):
    """One child process per slice. A native crash is skipped down to one image."""
    dst = ROOT / "tmp" / "wx" / ("h%d_%d.npz" % (start, stop))
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    proc = subprocess.run(
        [sys.executable, "-u", str(Path(__file__).resolve()),
         "--wechat-src", str(src), "--wechat-range", "%d:%d" % (start, stop),
         "--wechat-dst", str(dst)])
    if proc.returncode == 0 and dst.is_file():
        blob = np.load(dst, allow_pickle=True)
        return blob["hits"], blob["text"]
    if stop - start <= 1:
        print("wechat skip", start, "exit", proc.returncode, flush=True)
        return _wechat_empty(stop - start)
    mid = (start + stop) // 2
    left_hits, left_text = wechat_range(src, start, mid)
    right_hits, right_text = wechat_range(src, mid, stop)
    return (np.concatenate([left_hits, right_hits]),
            np.concatenate([left_text, right_text]))


def wechat_read(imgs):
    src = ROOT / "tmp" / "wx" / "in.npy"
    src.parent.mkdir(parents=True, exist_ok=True)
    np.save(src, np.ascontiguousarray(imgs))
    hits, texts = [], []
    step = 400
    done = 0
    for start in range(0, len(imgs), step):
        stop = min(start + step, len(imgs))
        part_hits, part_texts = wechat_range(src, start, stop)
        hits.append(part_hits)
        texts.append(part_texts)
        done += stop - start
        print("wechat", done, "/", len(imgs), flush=True)
    return np.concatenate(hits), np.concatenate(texts)


def wechat_hits(imgs):
    hits, _texts = wechat_read(imgs)
    return hits


def payload_split(hits, texts, expect):
    """Count the old hit rule and the same hit whose text equals the label."""
    read = np.asarray(hits).astype(bool)
    same = np.array([str(got) == str(want) for got, want in zip(texts, expect)], dtype=bool)
    match = read & same
    wrong = int((read & ~same).sum())
    return read, match, int(read.sum()), int(match.sum()), wrong


def level_cells(flags, ppe, levels):
    cells = []
    for value in levels:
        sel = np.isclose(ppe, value)
        cells.append("%d/%d" % (int(np.asarray(flags)[sel].sum()), int(sel.sum())))
    return cells


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--ruler", choices=["zbar", "zxing", "wechat"], default="zbar")
    ap.add_argument("--out", default="")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--payload", action="store_true")
    ap.add_argument("--wechat-src", default="")
    ap.add_argument("--wechat-range", default="")
    ap.add_argument("--wechat-dst", default="")
    args = ap.parse_args()
    if args.wechat_range:
        start, stop = (int(x) for x in args.wechat_range.split(":"))
        imgs = np.load(args.wechat_src)
        hits, texts = wechat_direct(imgs[start:stop])
        np.savez(args.wechat_dst, hits=hits,
                 text=np.array([str(t) for t in texts], dtype=object))
        return
    names = args.names or ["bicubic"]
    data = np.load(ROOT / "data" / ("fold%d_test.npz" % args.fold))
    ld, ppe, expect = qr_only(data)
    if args.payload:
        if expect is None:
            raise SystemExit("fold npz has no text field")
        run_payload(names, ld, ppe, expect, args)
        return
    print("qr crops", len(ld), "ruler", args.ruler, flush=True)
    levels = sorted(set(float(x) for x in ppe))
    retrained = any(n.startswith("barber:") for n in names)
    title = "BarBeR 第 %d 折，只计 QR，%s" % (args.fold, "重训" if retrained else "不重训")
    if args.ruler == "zxing":
        note = "尺子是 zxing-cpp 2.3.0。程序的 ok 只认固定原文，这里读出一段非空原文就算。"
    else:
        note = "尺子是 %s，正好读出 1 个码才算。" % args.ruler
    lines = ["# " + title, "",
             note, "",
             "| 网络 | " + " | ".join("%.1f" % v for v in levels) + " | 合计 |",
             "| --- | " + " | ".join("---" for _ in levels) + " | --- |"]
    for name in names:
        if name == "ld":
            stack = ld
        elif name == "bicubic":
            stack = np.stack([up_resize(img, cv2.INTER_CUBIC) for img in ld])
        elif name == "bilinear":
            stack = np.stack([up_resize(img, cv2.INTER_LINEAR) for img in ld])
        else:
            stack = torch_stack(name, ld, fold=args.fold)
            if stack is None:
                print(name, "no weights", flush=True)
                continue
        print(name, "shape", stack.shape, flush=True)
        if args.ruler == "zxing":
            hits = zxing_hits(stack)
        elif args.ruler == "wechat":
            hits = wechat_hits(stack)
        else:
            hits = zbar_hits(stack)
        cells = []
        total_hit = 0
        total = 0
        for v in levels:
            sel = np.isclose(ppe, v)
            hit = int(hits[sel].sum())
            n = int(sel.sum())
            cells.append("%d/%d" % (hit, n))
            total_hit += hit
            total += n
        lines.append("| %s | %s | %d/%d |" % (name, " | ".join(cells), total_hit, total))
        print(name, total_hit, "/", total, flush=True)
        if args.out:
            out = Path(args.out)
        elif args.ruler != "zbar" or args.fold:
            out = ROOT / "results" / ("rulers_fold%d.md" % args.fold)
        else:
            out = ROOT / "results" / ("retrain_fold0.md" if retrained else "zeroshot.md")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", out, flush=True)


def restore_stack(name, ld, fold):
    if name == "ld":
        return ld
    if name == "bicubic":
        return np.stack([up_resize(img, cv2.INTER_CUBIC) for img in ld])
    if name == "bilinear":
        return np.stack([up_resize(img, cv2.INTER_LINEAR) for img in ld])
    return torch_stack(name, ld, fold=fold)


def run_payload(names, ld, ppe, expect, args):
    """Score the old hit rule and an exact text match. Writes only --out."""
    levels = sorted(set(float(x) for x in ppe))
    readers = (("zbar", zbar_read), ("zxing", zxing_read), ("wechat", wechat_read))
    lines = [
        "# BarBeR 第 %d 折，只计 QR，读出对照标注" % args.fold,
        "",
        "种子 0 的重训权重，外加双三次。读出是原来的个数条件：zbar 和微信正好一个码，zxing 一段非空原文。",
        "一致是个数条件成立，且读出字符串与标注相同。UTF-8 原样比较，不去空格。错读 = 读出 − 一致。",
        "",
        "| 网络 | 尺子 | 读出 | 一致 | 错读 |",
        "| --- | --- | --- | --- | --- |",
    ]
    detail = [
        "",
        "## 分档",
        "",
        "| 网络 | 尺子 | 口径 | " + " | ".join("%.1f" % v for v in levels) + " | 合计 |",
        "| --- | --- | --- | " + " | ".join("---" for _ in levels) + " | --- |",
    ]
    out = Path(args.out) if args.out else ROOT / "results" / ("payload_fold%d.md" % args.fold)
    out.parent.mkdir(parents=True, exist_ok=True)
    for name in names:
        stack = restore_stack(name, ld, args.fold)
        if stack is None:
            print(name, "no weights", flush=True)
            continue
        print(name, "shape", stack.shape, flush=True)
        for ruler, reader in readers:
            hits, texts = reader(stack)
            read, match, read_n, match_n, wrong = payload_split(hits, texts, expect)
            lines.append("| %s | %s | %d/%d | %d/%d | %d |" % (
                name, ruler, read_n, len(expect), match_n, len(expect), wrong))
            detail.append("| %s | %s | 读出 | %s | %d/%d |" % (
                name, ruler, " | ".join(level_cells(read, ppe, levels)), read_n, len(expect)))
            detail.append("| %s | %s | 一致 | %s | %d/%d |" % (
                name, ruler, " | ".join(level_cells(match, ppe, levels)), match_n, len(expect)))
            print(name, ruler, "read", read_n, "match", match_n, "wrong", wrong, flush=True)
        out.write_text("\n".join(lines + detail) + "\n", encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
