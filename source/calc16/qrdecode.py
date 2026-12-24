"""Soft-decision decoder for version 1 QR symbols, with RS erasures.

Input is a 21x21 array of dark probabilities. Format information is matched
to the nearest of the 32 valid words (Hamming distance at most 3, both
copies), the data mask is removed, the 26 codewords are read in placement
order (MSB first), and Reed-Solomon decoding is tried with the f least
confident codewords marked as erasures, f = 0, 1, ..., up to the EC budget.
The first decode whose bit stream parses cleanly wins.
"""
import numpy as np
from reedsolo import ReedSolomonError, RSCodec

from qrmap import SIZE, _function_mask

ALNUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"
# (total codewords 26) -> data codewords per level for version 1
DATA_CW = {"L": 19, "M": 16, "Q": 13, "H": 9}
LEVEL_BITS = {1: "L", 0: "M", 3: "Q", 2: "H"}


def _bch_format(data):
    v = data << 10
    g = 0x537
    for i in range(14, 9, -1):
        if v & (1 << i):
            v ^= g << (i - 10)
    return ((data << 10) | v) ^ 0x5412


FORMATS = [(_bch_format(d), LEVEL_BITS[d >> 3], d & 7) for d in range(32)]


def _order():
    """(row, col) of every data bit in reading order."""
    func = _function_mask()
    out = []
    col = SIZE - 1
    upward = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(SIZE - 1, -1, -1) if upward else range(SIZE)
        for r in rows:
            for c in (col, col - 1):
                if not func[r, c]:
                    out.append((r, c))
        upward = not upward
        col -= 2
    return np.array(out)


ORDER = _order()


def _mask(k):
    i, j = np.indices((SIZE, SIZE))
    return [
        (i + j) % 2 == 0, i % 2 == 0, j % 3 == 0, (i + j) % 3 == 0,
        (i // 2 + j // 3) % 2 == 0, (i * j) % 2 + (i * j) % 3 == 0,
        ((i * j) % 2 + (i * j) % 3) % 2 == 0, ((i + j) % 2 + (i * j) % 3) % 2 == 0,
    ][k]


MASKS = [_mask(k) for k in range(8)]


def _format_bits(dark):
    """Both copies as zxing reads them; dark[row, col]."""
    def get(x, y):
        return int(dark[y, x])
    b1 = 0
    for i in range(6):
        b1 = (b1 << 1) | get(i, 8)
    b1 = (b1 << 1) | get(7, 8)
    b1 = (b1 << 1) | get(8, 8)
    b1 = (b1 << 1) | get(8, 7)
    for j in range(5, -1, -1):
        b1 = (b1 << 1) | get(8, j)
    b2 = 0
    for j in range(SIZE - 1, SIZE - 8, -1):
        b2 = (b2 << 1) | get(8, j)
    for i in range(SIZE - 8, SIZE):
        b2 = (b2 << 1) | get(i, 8)
    return b1, b2


def read_format(dark):
    b1, b2 = _format_bits(dark)
    best = None
    for word, level, mask in FORMATS:
        d = min(bin(word ^ b1).count("1"), bin(word ^ b2).count("1"))
        if best is None or d < best[0]:
            best = (d, level, mask)
    if best[0] > 3:
        return None
    return best[1], best[2]


class Bits:
    def __init__(self, data):
        self.bits = "".join(format(b, "08b") for b in data)
        self.pos = 0

    def take(self, n):
        if self.pos + n > len(self.bits):
            raise ValueError("short")
        v = int(self.bits[self.pos:self.pos + n], 2)
        self.pos += n
        return v

    def left(self):
        return len(self.bits) - self.pos


def parse(data):
    """Version 1 segments: numeric, alphanumeric, byte. None if malformed."""
    bits = Bits(data)
    out = []
    try:
        while bits.left() >= 4:
            mode = bits.take(4)
            if mode == 0:
                break
            if mode == 1:
                n = bits.take(10)
                s = ""
                while n >= 3:
                    s += "%03d" % bits.take(10)
                    n -= 3
                if n == 2:
                    s += "%02d" % bits.take(7)
                elif n == 1:
                    s += "%d" % bits.take(4)
                out.append(s)
            elif mode == 2:
                n = bits.take(9)
                s = ""
                while n >= 2:
                    v = bits.take(11)
                    if v >= 45 * 45:
                        return None
                    s += ALNUM[v // 45] + ALNUM[v % 45]
                    n -= 2
                if n:
                    v = bits.take(6)
                    if v >= 45:
                        return None
                    s += ALNUM[v]
                out.append(s)
            elif mode == 4:
                n = bits.take(8)
                out.append(bytes(bits.take(8) for _ in range(n)).decode("latin-1"))
            else:
                return None
    except ValueError:
        return None
    return "".join(out) if out else None


def codewords(dark, mask):
    flat = dark ^ MASKS[mask]
    bits = flat[ORDER[:, 0], ORDER[:, 1]].astype(np.uint8).reshape(26, 8)
    return [int("".join(map(str, row)), 2) for row in bits]


def decode(prob, max_erase=None, conf=None):
    """prob: 21x21 dark probability. Returns (text or None, erasures used)."""
    prob = np.asarray(prob, np.float64)
    dark = prob > 0.5
    fmt = read_format(dark)
    if fmt is None:
        return None, -1
    level, mask = fmt
    ndata = DATA_CW[level]
    nsym = 26 - ndata
    cw = codewords(dark, mask)
    mconf = np.abs(prob - 0.5) if conf is None else conf
    per_bit = mconf[ORDER[:, 0], ORDER[:, 1]].reshape(26, 8)
    cw_conf = per_bit.min(1)
    order = list(np.argsort(cw_conf))
    rs = RSCodec(nsym, nsize=255, fcr=0, prim=0x11D, generator=2)
    limit = nsym if max_erase is None else min(max_erase, nsym)
    for f in range(0, limit + 1):
        try:
            msg, _full, _pos = rs.decode(bytearray(cw), erase_pos=order[:f] if f else None)
        except (ReedSolomonError, ZeroDivisionError, IndexError, ValueError):
            continue
        text = parse(bytes(msg[:ndata]))
        if text:
            return text, f
    return None, -1
