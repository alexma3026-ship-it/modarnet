"""Module-to-codeword map for a version 1 QR symbol, and RS budget checks.

Version 1 has 21x21 modules and exactly 208 data modules: 26 codewords of
8 bits, no remainder bits. At level M there are 10 EC codewords; the decoder
can fix e errors and f erasures when 2e + f <= 10. zxing-cpp 2.3.0 uses the
full budget: flipping whole codewords on a clean symbol, it still reads 5 and
fails at 6 (map2.py self check), so an error-only decoder fixes 5.
"""
import numpy as np

SIZE = 21
CODEWORDS = 26
EC_M = 10
ERR_ONLY_M = 5


def _function_mask():
    m = np.zeros((SIZE, SIZE), bool)
    m[0:9, 0:9] = True
    m[0:9, SIZE - 8:] = True
    m[SIZE - 8:, 0:9] = True
    m[6, :] = True
    m[:, 6] = True
    m[SIZE - 8, 8] = True
    return m


def codeword_index():
    """SIZE x SIZE array: codeword number for data modules, -1 elsewhere."""
    func = _function_mask()
    index = -np.ones((SIZE, SIZE), int)
    bit = 0
    col = SIZE - 1
    upward = True
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(SIZE - 1, -1, -1) if upward else range(SIZE)
        for r in rows:
            for c in (col, col - 1):
                if not func[r, c]:
                    index[r, c] = bit // 8
                    bit += 1
        upward = not upward
        col -= 2
    assert bit == CODEWORDS * 8, bit
    return index


CW = codeword_index()


def codeword_errors(module_wrong):
    """module_wrong: SIZE x SIZE bool. Returns per-codeword wrong flags."""
    wrong = np.zeros(CODEWORDS, bool)
    for k in range(CODEWORDS):
        wrong[k] = bool(module_wrong[CW == k].any())
    return wrong


def codeword_conf(module_conf):
    """Codeword confidence is the weakest of its 8 modules."""
    return np.array([module_conf[CW == k].min() for k in range(CODEWORDS)])


def fixable_plain(cw_wrong):
    return int(cw_wrong.sum()) <= ERR_ONLY_M


def fixable_erasure(cw_wrong, cw_conf):
    """Best case over f lowest-confidence erasures: some f with 2e + f <= 10."""
    order = np.argsort(cw_conf)
    for f in range(0, EC_M + 1):
        erased = np.zeros(CODEWORDS, bool)
        erased[order[:f]] = True
        e = int((cw_wrong & ~erased).sum())
        if 2 * e + f <= EC_M:
            return True, f
    return False, -1
