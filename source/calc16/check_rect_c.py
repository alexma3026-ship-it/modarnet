"""C rectify (c/qr_rectify.c via c/rect_test_pc) against finders.py on the 256
outputs of the given entries: grid-fail real frames and the synthetic hard
test set. Reads count as in table 1 (zxing original or rectified)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import slot  # noqa: E402
from common import PAYLOAD, wsl_path  # noqa: E402


def run_c(paths):
    out = {}
    for k in range(0, len(paths), 200):
        part = paths[k:k + 200]
        cmd = ["wsl", "-e", wsl_path(ROOT / "c" / "rect_test_pc")] + [wsl_path(p) for p in part]
        text = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, encoding="utf-8", errors="replace").stdout
        for line in text.splitlines():
            if line.startswith("CSV,"):
                f = line[4:].split(",", 6)
                out[f[0]] = {"found": int(f[1]), "us": int(f[2]), "orig": f[5], "rect": f[6]}
    return out


def main():
    texts = slot.synth_payloads()
    for entry in sys.argv[1:] or ["bilinear", "ours"]:
        res = json.loads((ROOT / "results" / "table1" / (entry + ".json")).read_text(encoding="utf-8"))
        jobs = [(r["set"], ROOT / "tmp" / "out" / entry / (r["stem"] + ".pgm"), PAYLOAD, r)
                for r in res["rows"] if not r["grid"]]
        jobs += [("synth", ROOT / "tmp" / "table1" / entry / ("s_%04d.pgm" % i), texts[i], s)
                 for i, s in enumerate(res["synth"]) if s["valid"]]
        got = run_c([p for _s, p, _t, _r in jobs])
        tally = {}
        for s, p, t, r in jobs:
            g = got[wsl_path(p)]
            ok_c = int(g["orig"] == t or g["rect"] == t)
            row = tally.setdefault(s, [0, 0, 0, [], 0, 0, 0])
            row[0] += ok_c
            row[1] += r["rect"]
            row[2] += 1
            row[3].append(g["us"])
            row[4] += int(g["orig"] == t)
            row[5] += r["zx"]
            row[6] += g["found"]
        for s, (c, py, n, us, oc, opy, found) in tally.items():
            us.sort()
            print("%s %s n=%d C %d python %d | original C %d python %d | found %d | rect us median %d"
                  % (entry, s, n, c, py, oc, opy, found, us[len(us) // 2]))


if __name__ == "__main__":
    main()
