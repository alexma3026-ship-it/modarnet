"""Every network for the slot in table 1: 1x128x128 in [0,1] -> 1x256x256.

Reference implementations come from the Mosaic-SR repository (3rd-party, the
same code its paper compares against) where they exist; the rest follow the
papers. All take and return one grey channel.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
MOSAIC = REPO / "qr_research" / "ext" / "mosaic-sr" / "3rd-party"
ADNET = REPO / "qr_research" / "ext" / "ADNet"
LENET_W = ADNET / "experiment" / "LENet" / "models" / "LENet.pth"
sys.path.insert(0, str(MOSAIC))
sys.path.insert(0, str(ADNET))

from ESPCN.model import ESPCN as MosaicESPCN  # noqa: E402
from FSRCNN import FSRCNN as mosaic_fsrcnn  # noqa: E402
from QRCNN import QRCNN  # noqa: E402
from IMDN.imdn import IMDN_RTC  # noqa: E402
from ECBSR.ecbsr import ECBSR  # noqa: E402
from ECBSR.ecb import SeqConv3x3  # noqa: E402
from ESR.eSR import edgeSR_TR  # noqa: E402


class LayerNorm2d(nn.Module):
    """Same maths as basicsr's LayerNorm2d, without its torchvision imports."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + self.eps).sqrt()
        return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


def _load_lenet():
    import importlib.util
    import types
    for name in ("basicsr", "basicsr.archs"):
        sys.modules.setdefault(name, types.ModuleType(name))
    util = types.ModuleType("basicsr.archs.arch_util")
    util.LayerNorm2d = LayerNorm2d
    sys.modules["basicsr.archs.arch_util"] = util
    spec = importlib.util.spec_from_file_location(
        "lenet_arch", ADNET / "basicsr" / "archs" / "LENet_arch.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LENet


LENet = _load_lenet()


class Up(nn.Module):
    """Interpolate x2 first, then a same-size network (SRCNN, LENet)."""

    def __init__(self, body, mode="bicubic", channels=1, scale=2):
        super().__init__()
        self.body = body
        self.mode = mode
        self.channels = channels
        self.scale = scale

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale, mode=self.mode,
                          align_corners=False if self.mode != "nearest" else None)
        if self.channels == 3:
            y = self.body(x.repeat(1, 3, 1, 1)).mean(1, keepdim=True)
        else:
            y = self.body(x)
        if self.scale != 2:
            y = F.interpolate(y, size=(256, 256), mode="area")
        return y


class Bicubic(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)


def srcnn():
    """Dong et al. 9-1-5, 64 and 32 filters, on the bicubic-upsampled image."""
    return Up(nn.Sequential(
        nn.Conv2d(1, 64, 9, padding=4), nn.ReLU(inplace=True),
        nn.Conv2d(64, 32, 1), nn.ReLU(inplace=True),
        nn.Conv2d(32, 1, 5, padding=2)))


class ResBlock(nn.Module):
    def __init__(self, c, scale=1.0):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.scale = scale

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(x))) * self.scale


class EDSRBaseline(nn.Module):
    """Lim et al. baseline: 16 residual blocks, 64 channels, x2 pixel shuffle."""

    def __init__(self, blocks=16, c=64):
        super().__init__()
        self.head = nn.Conv2d(1, c, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(c) for _ in range(blocks)],
                                  nn.Conv2d(c, c, 3, padding=1))
        self.tail = nn.Sequential(nn.Conv2d(c, 4 * c, 3, padding=1), nn.PixelShuffle(2),
                                  nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x):
        h = self.head(x)
        return self.tail(h + self.body(h))


class RepConv(nn.Module):
    """3x3 + 1x1 (+ identity when shapes match) in training, one 3x3 deployed."""

    def __init__(self, cin, cout):
        super().__init__()
        self.k3 = nn.Conv2d(cin, cout, 3, padding=1)
        self.k1 = nn.Conv2d(cin, cout, 1)
        self.idt = cin == cout
        self.fused = None

    def forward(self, x):
        if self.fused is not None:
            return self.fused(x)
        y = self.k3(x) + self.k1(x)
        return y + x if self.idt else y

    @torch.no_grad()
    def fuse(self):
        if self.fused is not None:
            return
        w = self.k3.weight.clone()
        b = self.k3.bias.clone() + self.k1.bias
        w[:, :, 1:2, 1:2] += self.k1.weight
        if self.idt:
            for i in range(w.shape[0]):
                w[i, i, 1, 1] += 1.0
        conv = nn.Conv2d(w.shape[1], w.shape[0], 3, padding=1)
        conv.weight.copy_(w)
        conv.bias.copy_(b)
        self.fused = conv


class RepECB(RepConv):
    """RepConv plus ECBSR's four training branches. fuse() is still one 3x3.

    Added branches, from ECBSR: 1x1 then 3x3, and 1x1 onto fixed Sobel-x,
    Sobel-y and Laplacian kernels. ReLU stays outside the block, so the
    deployed graph is unchanged. depth_multiplier=2 matches ECBSR.
    """

    def __init__(self, cin, cout, depth_multiplier=2.0):
        super().__init__(cin, cout)
        self.expand = SeqConv3x3("conv1x1-conv3x3", cin, cout, depth_multiplier)
        self.sobel_x = SeqConv3x3("conv1x1-sobelx", cin, cout, -1)
        self.sobel_y = SeqConv3x3("conv1x1-sobely", cin, cout, -1)
        self.laplacian = SeqConv3x3("conv1x1-laplacian", cin, cout, -1)

    def forward(self, x):
        if self.fused is not None:
            return self.fused(x)
        y = super().forward(x)
        return y + self.expand(x) + self.sobel_x(x) + self.sobel_y(x) + self.laplacian(x)

    @torch.no_grad()
    def fuse(self):
        if self.fused is not None:
            return
        super().fuse()
        for branch in (self.expand, self.sobel_x, self.sobel_y, self.laplacian):
            kernel, bias = branch.rep_params()
            self.fused.weight.add_(kernel)
            self.fused.bias.add_(bias)


class LRSRN(nn.Module):
    """Gankhuyag et al. CVPRW 2023: feature conv, 4 RepConv blocks, residual
    add, transition conv, pixel shuffle. 32 channels, RepConv everywhere."""

    def __init__(self, c=32, blocks=4):
        super().__init__()
        self.fe = RepConv(1, c)
        self.bb = nn.Sequential(*[nn.Sequential(RepConv(c, c), nn.ReLU(inplace=True))
                                  for _ in range(blocks)])
        self.tr = RepConv(c, 4)
        self.ps = nn.PixelShuffle(2)

    def forward(self, x):
        f0 = self.fe(x)
        return self.ps(self.tr(f0 + self.bb(f0)))


class MosaicSR(nn.Module):
    """Vezzali et al. ICIP 2025, three steps, run in full (no per-patch exit).

    Each step: 7x7 conv on the input, concat with the previous embedding,
    1x1 convs, 2x2 stride-2 transposed conv with sigmoid. Channels as in the
    official training script: [16,16], [32,32,16], [96,64,32].
    """

    def __init__(self, ch=((16, 16), (32, 32, 16), (96, 64, 32)), slope=0.1):
        super().__init__()
        self.slope = slope
        self.k7 = nn.ModuleList()
        self.mix = nn.ModuleList()
        self.out = nn.ModuleList()
        prev = 0
        for c in ch:
            self.k7.append(nn.Conv2d(1, c[0], 7, padding=3))
            layers = []
            cin = c[0] + prev
            for co in c[1:]:
                layers.append(nn.Conv2d(cin, co, 1))
                cin = co
            self.mix.append(nn.ModuleList(layers))
            self.out.append(nn.ConvTranspose2d(cin, 1, 2, stride=2))
            prev = cin
        self.all_steps = False

    def forward(self, x):
        emb = None
        outs = []
        for k7, mix, out in zip(self.k7, self.mix, self.out):
            h = F.leaky_relu(k7(x), self.slope)
            if emb is not None:
                h = torch.cat([emb, h], 1)
            for conv in mix:
                h = F.leaky_relu(conv(h), self.slope)
            emb = h
            outs.append(torch.sigmoid(out(h)))
        return outs if self.all_steps else outs[-1]


class ModuleClassifier(nn.Module):
    """CN202411052580 style: fully convolutional, depthwise-separable 3x3,
    predicts per position whether the cell is dark; read out on the cell grid.

    Output is the dark logit at 128 resolution. The slot samples it on a
    21x21 grid spread over the crop and draws a clean code from the bits.
    """

    def __init__(self, c=32, depth=5):
        super().__init__()
        layers = [nn.Conv2d(1, c, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth):
            layers += [nn.Conv2d(c, c, 3, padding=1, groups=c), nn.Conv2d(c, c, 1),
                       nn.ReLU(inplace=True)]
        layers.append(nn.Conv2d(c, 1, 1))
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x)


class ModARNet(nn.Module):
    """ModARNet: module-aware restoration for the RK3568 slot.

    Two scales: a full-resolution path (RepConv x2) and a half-resolution
    context path (stride-2 conv, RepConv x3, pixel-shuffle back), joined by
    addition, then a RepConv head and pixel shuffle to a 256 logit map. With
    cond=True a second input channel carries the zxing box side over 256 as a
    constant plane, so blur in crop pixels can be told from blur in the
    preview. Only conv, ReLU, add, concat and pixel shuffle: RKNN INT8 friendly.
    The output is the dark/white logit; the slot shows sigmoid(logit) to the
    decoder, and the module classifier loss is taken at true module centres.
    """

    def __init__(self, c=32, cm=48, cond=True, context=True, block="rep"):
        super().__init__()
        if block not in ("rep", "ecb"):
            raise ValueError(block)
        self.cond = cond
        self.context = context
        self.block = block
        Conv = RepECB if block == "ecb" else RepConv
        cin = 2 if cond else 1
        self.stem = nn.Sequential(Conv(cin, c), nn.ReLU(inplace=True))
        if context:
            self.down = nn.Sequential(nn.Conv2d(c, cm, 3, stride=2, padding=1), nn.ReLU(inplace=True))
            self.mid = nn.Sequential(*[nn.Sequential(Conv(cm, cm), nn.ReLU(inplace=True))
                                       for _ in range(3)])
            self.up = nn.Sequential(nn.Conv2d(cm, 4 * c, 1), nn.PixelShuffle(2))
        self.body = nn.Sequential(*[nn.Sequential(Conv(c, c), nn.ReLU(inplace=True))
                                    for _ in range(2)])
        self.head = nn.Sequential(Conv(c, 4), nn.PixelShuffle(2))
        self.logits = False

    def forward(self, x):
        if self.cond and x.shape[1] == 1:
            x = torch.cat([x, torch.full_like(x, 0.35)], 1)
        s = self.stem(x)
        if self.context:
            s = s + self.up(self.mid(self.down(s)))
        logit = self.head(self.body(s))
        return logit if self.logits else torch.sigmoid(logit)


class Calc11ESPCN(nn.Module):
    """The deployed QR ESPCN (3-channel copies of the grey crop)."""

    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(REPO / "calc11"))
        from train_qr import ESPCN
        self.net = ESPCN()
        self.net.load_state_dict(torch.load(REPO / "calc11" / "qr_espcn_x2.pt",
                                            map_location="cpu", weights_only=True))

    def forward(self, x):
        return self.net(x.repeat(1, 3, 1, 1))[:, :1]


def lenet(pretrained=True, scale=2):
    body = LENet(in_ch=3, base_ch=16)
    if pretrained:
        state = torch.load(LENET_W, map_location="cpu", weights_only=False)["params"]
        body.load_state_dict(state)
    return Up(body, mode="bilinear", channels=3, scale=scale)


def build(name):
    if name == "bicubic":
        return Bicubic()
    if name == "srcnn":
        return srcnn()
    if name == "fsrcnn":
        return mosaic_fsrcnn()
    if name == "espcn":
        return MosaicESPCN()
    if name == "edsr":
        return EDSRBaseline()
    if name == "imdn_rtc":
        return IMDN_RTC(in_nc=1, out_nc=1)
    if name == "ecbsr":
        return ECBSR(module_nums=4, channel_nums=16, with_idt=False, act_type="prelu",
                     scale=2, colors=1)
    if name == "esr":
        return edgeSR_TR("eSR-TR_s2_K7_C16")
    if name in ("qrcnn", "tanaka"):
        return QRCNN(final_activation="sigmoid", sr=2)
    if name == "mosaic":
        return MosaicSR()
    if name == "lrsrn":
        return LRSRN()
    if name == "lenet_pre":
        return lenet(True)
    if name == "lenet_pre4":
        return lenet(True, scale=4)
    if name == "lenet":
        return lenet(False)
    if name == "modcls":
        return ModuleClassifier()
    if name == "calc11":
        return Calc11ESPCN()
    if name == "ours_l1_nocontext":
        return ModARNet(cond=False, context=False)
    if name.startswith("ours"):
        block = "ecb" if "ecb" in name.split("_") else "rep"
        model = ModARNet(cond="nocond" not in name, block=block)
        return fuse_all(model) if "qat" in name else model
    raise KeyError(name)


TABLE1 = ["bicubic", "srcnn", "fsrcnn", "espcn", "edsr", "imdn_rtc", "ecbsr", "esr", "qrcnn",
          "tanaka", "mosaic", "lrsrn", "lenet_pre", "lenet", "modcls"]


def fuse_all(model):
    for m in model.modules():
        if isinstance(m, RepConv):
            m.fuse()
    return model
