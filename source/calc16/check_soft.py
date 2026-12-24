"""Where do the soft-reader reads come from? Own 4-corner grid with hard
decisions only, versus erasures, versus the mean-quad fallback grid."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "calc15"))
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402

import table1  # noqa: E402
import slot  # noqa: E402
from common import PAYLOAD, read_gray  # noqa: E402


def main():
    entry = sys.argv[1] if len(sys.argv) > 1 else "ours"
    model, _fn = table1.load_entry(entry)
    soft = slot.soft_reader(model)
    res = json.loads((table1.OUT / (entry + ".json")).read_text(encoding="utf-8"))
    rows = [r for r in res["rows"] if not r["grid"]]
    for tag in ("v003", "v002", "calc10"):
        part = [r for r in rows if r["set"] == tag]
        hard = erase = found = 0
        used = []
        for r in part:
            g = read_gray(r["crop"])
            t0, _f0, fd = soft(g, r["side"], max_erase=0)
            t1, f1, _ = soft(g, r["side"])
            hard += t0 == PAYLOAD
            erase += t1 == PAYLOAD
            found += fd
            if t1 == PAYLOAD:
                used.append(f1)
        print("%s %d  zxing %d  own grid hard %d  + erasures %d  corners found %d  erasures used %s"
              % (tag, len(part), sum(r["zx"] for r in part), hard, erase, found, sorted(used)))


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
