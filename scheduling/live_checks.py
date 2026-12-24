"""Supporting checks for the live-preview section, from the per-frame logs only.

    python scheduling/live_checks.py

  1. reads of `orig` against `par` / `early`, per session and pooled;
  2. reads of the rectification step R and of the fallback (rectified network output);
  3. NPU wait w left after the prefix, with and without the calibrated overheads;
  4. retrospective "skip R" estimate on the `early` frames of P3;
  5. resampled intervals of r_early - r_par, by frame and by blocks of log rows.

`logs/orig_live.csv` holds the `orig` frames of the twelve sessions.
"""
import csv
from collections import defaultdict

import numpy as np

import evaluate_scheduling as E

N_BOOT = 5000


def load_orig():
    out = defaultdict(list)
    with open(E.LOGS / "orig_live.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["session_id"]].append(
                {"mode": "orig", "read": r["read"] == "1", "us": int(r["side_us"]),
                 "n": float(r["n"]) if r["n"] else None})
    return out


def flags(rows, B):
    return np.array([r["read"] and r["us"] / 1000.0 <= B for r in rows], float)


def diff_ci(pairs, rng):
    """95% interval of the pooled difference a - b, frames resampled within session and schedule."""
    d = []
    for _ in range(N_BOOT):
        a = np.concatenate([rng.choice(x, len(x)) for x, _ in pairs])
        b = np.concatenate([rng.choice(y, len(y)) for _, y in pairs])
        d.append(100 * (a.mean() - b.mean()))
    return np.percentile(d, [2.5, 97.5])


def block_ci(rows, B, L, rng):
    m = np.array([r["mode"] == "early" for r in rows])
    ok = flags(rows, B)
    n, d = len(rows), []
    for _ in range(N_BOOT):
        start = rng.integers(0, n, -(-n // L))
        i = ((start[:, None] + np.arange(L)) % n).ravel()[:n]
        if m[i].any() and not m[i].all():
            d.append(100 * (ok[i][m[i]].mean() - ok[i][~m[i]].mean()))
    return np.percentile(d, [2.5, 97.5])


def main():
    with open(E.LOGS / "sessions_manifest.csv", encoding="utf-8") as f:
        man = list(csv.DictReader(f))
    ids = [m["session_id"] for m in man if m["batch"] in ("P1", "P2", "P3")]
    data = {m["session_id"]: E.load_csv(m["session_id"]) for m in man}
    orig = load_orig()
    o0, h, _, _ = E.calibrate_overhead([data[s] for s in ids])
    rng = np.random.default_rng(0)
    of = lambda s, m: orig[s] if m == "orig" else [r for r in data[s] if r["mode"] == m]  # noqa: E731

    print("1. In-frame reads at %.2f ms, difference to orig in pp [95%% interval]" % E.B0)
    for s in ids:
        o = flags(of(s, "orig"), E.B0)
        line = "  %-15s orig %3d/%3d" % (s, o.sum(), len(o))
        for m in ("par", "early"):
            x = flags(of(s, m), E.B0)
            if len(x):
                lo, hi = diff_ci([(x, o)], rng)
                line += " | %s %3d/%3d %+5.1f [%+.1f, %+.1f]" % (
                    m, x.sum(), len(x), 100 * (x.mean() - o.mean()), lo, hi)
        npu = {m: np.median([r["n"] for r in of(s, m) if r["n"] is not None])
               for m in ("orig", "par") if of(s, m)}
        print(line + " | NPU round trip orig %.1f par %.1f ms" % (npu["orig"], npu["par"]))
    for name, group, modes in (("P1+P2", [s for s in ids if s[:2] != "P3"], ("par",)),
                               ("P3", list(E.P3_IDS), ("par", "early"))):
        for m in modes:
            pairs = [(flags(of(s, m), E.B0), flags(of(s, "orig"), E.B0)) for s in group]
            a, b = (np.concatenate(z) for z in zip(*pairs))
            lo, hi = diff_ci(pairs, rng)
            print("  pooled %-5s %-5s %d/%d (%.1f%%) vs orig %d/%d (%.1f%%): %+.1f [%+.1f, %+.1f]" % (
                name, m, a.sum(), len(a), 100 * a.mean(), b.sum(), len(b), 100 * b.mean(),
                100 * (a.mean() - b.mean()), lo, hi))

    print("2/3. Step yields without a deadline; median NPU wait w after the prefix (ms)")
    for s in data:
        rows = data[s]
        R = [r for r in rows if r["birect"] >= 0]
        F = [r for r in rows if r["netrect"] >= 0]
        t = [(r["n"], r["g"], r["b"]) for r in rows if None not in (r["n"], r["g"], r["b"])]
        n, g, b = np.array(t).T
        print("  %-15s R %3d/%3d  fallback %3d/%3d | w %.1f, without overheads %.1f (%d frames)" % (
            s, sum(r["birect"] == 1 for r in R), len(R), sum(r["netrect"] == 1 for r in F), len(F),
            np.median(np.maximum(0, n - g - b - h)), np.median(np.maximum(0, n - g - b)), len(t)))
    print("     median c_R (ms) when R read / when R failed")
    for s in data:
        c = {k: [r["cR"] for r in data[s] if r["birect"] == k and r["cR"] is not None] for k in (1, 0)}
        print("  %-15s %s" % (s, " / ".join("%.1f (%d)" % (np.median(c[k]), len(c[k])) if c[k] else "-" for k in (1, 0))))
    for m in ("par", "early"):
        f = [r["us"] / 1000 for r in of("P3_defocus", m) if r["netrect"] >= 0]
        print("  P3_defocus %-5s frames that ran the fallback: %d, median return %.1f ms" % (m, len(f), np.median(f)))

    print("4. Skip-R estimate on early frames: c_R removed when R failed, reads by R counted as lost")
    for s in E.P3_IDS:
        e = of(s, "early")
        for B in (33.3, 39.98, 50.0, 66.7):
            k = sum(r["read"] and r["birect"] != 1
                    and r["us"] / 1000 - (r["cR"] if r["netrect"] == 1 else 0) <= B for r in e)
            print("  %-13s B=%5.2f  par %5.1f  early %5.1f  skip-R %5.1f (%d/%d)" % (
                s, B, 100 * flags(of(s, "par"), B).mean(), 100 * flags(e, B).mean(), 100 * k / len(e), k, len(e)))

    print("5. r_early - r_par in pp, 95% interval by frame / by blocks of 10 / of 20 log rows")
    for s in E.P3_IDS:
        for B in (33.3, 39.98, 50.0):
            d = 100 * (flags(of(s, "early"), B).mean() - flags(of(s, "par"), B).mean())
            print("  %-13s B=%5.2f %+5.1f " % (s, B, d)
                  + " ".join("[%+.1f, %+.1f]" % tuple(block_ci(data[s], B, L, rng)) for L in (1, 10, 20)))


if __name__ == "__main__":
    main()
