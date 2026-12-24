"""Shared paths for the BarBeR QR INT8 board run."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CALC17 = ROOT.parent / "calc17"
OLD_NETS = ("ours", "espcn", "ecbsr_M4C8", "ecbsr_M4C16")
NEW_NETS = ("lrsrn", "spanv2_c8", "tsr_c8", "mosaic")
NETS = OLD_NETS + NEW_NETS
TRAIN_FOLDS = (1, 2, 3)
ALL_FOLDS = (0, 1, 2, 3)
STEPS = 24000
HDC = r"C:\Program Files\Huawei\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe"


def ckpt_path(net, fold):
    return ROOT / "ckpt" / ("%s_barber%d_last.pt" % (net, fold))


def train_npz(fold):
    if fold == 0:
        return CALC17 / "data" / "fold0_train.npz"
    return ROOT / "data" / ("fold%d_train.npz" % fold)


def test_npz(fold):
    return ROOT / "data" / ("fold%d_test.npz" % fold)


def log_path(net, fold):
    return ROOT / "results" / "train" / ("%s_f%d.json" % (net, fold))
