"""BarBeR networks for calc25, including the 2024-2026 comparison set."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [
    r"C:\py\calc15",
    str(ROOT.parent / "calc17"),
    str(ROOT.parent / "calc20"),
    str(ROOT.parent / "calc16"),
    str(ROOT.parent / "qr_research" / "ext" / "mosaic-sr"),
    str(ROOT.parent / "qr_research" / "ext" / "mosaic-sr" / "3rd-party"),
]

import nets  # noqa: E402
import nets20  # noqa: E402
import train_barber as tb  # noqa: E402

OLD = ("ours", "espcn", "ecbsr_M4C8", "ecbsr_M4C16")
NEW = ("lrsrn", "spanv2_c8", "tsr_c8", "mosaic")
ALL = OLD + NEW


def build_train(name):
    """Return model, optimizer, scheduler, loss kind, schedule unit."""
    if name in OLD:
        return tb.build(name)
    if name == "lrsrn":
        return tb._adam_cosine(nets.LRSRN(), "l1")
    if name == "spanv2_c8":
        return tb._adam_cosine(nets20.SPANV2QR(8), "l1")
    if name == "tsr_c8":
        return tb._adam_cosine(nets20.TSRQR(8), "l1")
    if name == "mosaic":
        model = nets.MosaicSR()
        model.all_steps = True
        return tb._adam_cosine(model, "mosaic")
    raise SystemExit("unknown net %s" % name)


def loss_of(kind, out, hd):
    if kind == "mosaic":
        return sum((step - hd).abs().mean() for step in out)
    return tb.loss_of(kind, out, hd)


def deploy(name, model):
    if name.startswith("ecbsr"):
        from ECBSR.plainsr import PlainSR
        from reparameterize import reparameterize_ECBSR
        channels = 16 if name.endswith("C16") else 8
        plain = PlainSR(module_nums=4, channel_nums=channels, act_type="prelu",
                        scale=2, colors=1)
        model = reparameterize_ECBSR(model, plain)
    elif name.startswith("spanv2") or name.startswith("tsr"):
        model = nets20.deploy(model)
    elif name == "mosaic":
        model.all_steps = False
    else:
        nets.fuse_all(model)
    model.eval()
    return model
