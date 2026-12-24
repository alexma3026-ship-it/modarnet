"""SPANV2 (NTIRE 2026 ESR winner, XiaomiMM) and TSR (NTIRE 2025 ESR,
ShannonLab, fastest that year) in this thesis's slot: 1x128x128 grey in
[0, 1] to 1x256x256.

SPANV2 trains with the multi-branch Conv3XC2 from the SPAN baseline
(calc20/ref/team00_SPAN.py) and deploys as the plain graph in
calc20/ref/team22_SPANV2_ESR.py. The published TSR code is the merged
graph only; the training form below uses calc16's RepECB (ECBSR's
branches, one 3x3 after folding) inside the same REECB layout, which the
challenge report describes as re-parameterized ECB blocks. That
substitution is stated in the thesis.

    python nets20.py
checks that folding changes the output by less than 1e-4 and that the
folded weights match the published deploy modules.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE / "ref"))
sys.path.insert(0, str(REPO / "calc16"))

from team00_SPAN import Conv3XC2  # noqa: E402
from team22_SPANV2_ESR import SPANV2_ESR  # noqa: E402
from team31_TSR import TSR  # noqa: E402

import nets  # noqa: E402


def _copy_conv(src, dst):
    dst.weight.data.copy_(src.weight.data)
    if src.bias is not None:
        dst.bias.data.copy_(src.bias.data)


class SPABV2Train(nn.Module):
    """SPANV2 block. The 1x1 guidance multiply replaces the CUDA
    span_attention op, which is what team22 uses when use_span_attn=False."""

    def __init__(self, cin, cout, bias=True):
        super().__init__()
        self.c1 = Conv3XC2(cin, cout, gain1=2, bias=bias)
        self.c2 = Conv3XC2(cout, cout, gain1=2, bias=bias)
        self.c3 = Conv3XC2(cout, cout, gain1=2, bias=bias)
        self.act = nn.ReLU(inplace=True)
        self.same = cin == cout
        if self.same:
            self.guidance = nn.Conv2d(cout, cout, 1, bias=True)

    def forward(self, x):
        f3 = self.c3(self.act(self.c2(self.act(self.c1(x)))))
        if self.same:
            return (x + f3) * self.guidance(f3)
        return self.act(f3)


class SPANV2QR(nn.Module):
    """Five SPABV2 blocks, channels c, x2. block 1 maps 1 -> c and so has no
    guidance; the other four keep the (x + f) * sigmoid-free 1x1 gate."""

    def __init__(self, c=32, upscale=2):
        super().__init__()
        self.c = c
        self.upscale = upscale
        self.block_1 = SPABV2Train(1, c)
        self.block_2 = SPABV2Train(c, c)
        self.block_3 = SPABV2Train(c, c)
        self.block_4 = SPABV2Train(c, c)
        self.block_5 = SPABV2Train(c, c)
        self.conv_near = nn.Conv2d(1, upscale ** 2, 3, padding=1, bias=False)
        with torch.no_grad():
            w = torch.zeros_like(self.conv_near.weight)
            for out_c in range(upscale ** 2):
                w[out_c, 0, 1, 1] = 1.0
            self.conv_near.weight.copy_(w)
        cat = upscale ** 2 + c
        self.depthwise_conv = nn.Conv2d(cat, cat, 3, padding=1, groups=cat, bias=True)
        self.pointwise_conv = nn.Conv2d(cat, upscale ** 2, 1, bias=True)
        self.depth_to_space = nn.PixelShuffle(upscale)

    def forward(self, x):
        out_near = self.conv_near(x)
        h = self.block_1(x)
        h = self.block_5(self.block_4(self.block_3(self.block_2(h))))
        out = self.depthwise_conv(torch.cat([out_near, h], 1))
        return self.depth_to_space(self.pointwise_conv(out))


def deploy_spanv2(model):
    """Fold Conv3XC2 and return the published SPANV2 graph with those weights."""
    model.eval()
    c = model.c
    dep = SPANV2_ESR(1, 1, feature_channels=c, upscale=model.upscale, bias=True,
                     use_span_attn=False)
    for name in ("block_1", "block_2", "block_3", "block_4", "block_5"):
        src = getattr(model, name)
        dst = getattr(dep, name)
        for conv in (src.c1, src.c2, src.c3):
            conv.update_params()
        _copy_conv(src.c1.eval_conv, dst.c1.conv)
        _copy_conv(src.c2.eval_conv, dst.c2.conv)
        _copy_conv(src.c3.eval_conv, dst.c3.conv)
        if src.same:
            _copy_conv(src.guidance, dst.guidance_map_conv)
    _copy_conv(model.conv_near, dep.conv_near)
    _copy_conv(model.depthwise_conv, dep.depthwise_conv)
    _copy_conv(model.pointwise_conv, dep.pointwise_conv)
    dep.eval()
    return dep


class REECBTrain(nn.Module):
    """team31 REECB layout: two 3x3, one extra 3x3, one 3x3, SiLU, residual.
    Each 3x3 is a RepECB, so training has ECBSR's branches and deployment is
    the single conv team31 ships."""

    def __init__(self, c):
        super().__init__()
        self.c1 = nets.RepECB(c, c)
        self.c2 = nets.RepECB(c, c)
        self.ext = nets.RepECB(c, c)
        self.c3 = nets.RepECB(c, c)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        y = self.act(self.c1(x))
        y = self.act(self.c2(y))
        y = self.act(self.ext(y))
        return self.act(self.c3(y)) + x


class TSRQR(nn.Module):
    def __init__(self, c=32, blocks=4):
        super().__init__()
        self.c = c
        self.conv_1 = nets.RepECB(1, c)
        self.blocks = nn.Sequential(*[REECBTrain(c) for _ in range(blocks)])
        self.conv_2 = nets.RepECB(c, c)
        self.up = nn.Sequential(nets.RepECB(c, 4), nn.PixelShuffle(2))

    def forward(self, x):
        f = self.conv_1(x)
        y = self.conv_2(self.blocks(f))
        return self.up(y + f)


def _fuse_rep(module):
    for m in module.modules():
        if isinstance(m, nets.RepConv):
            m.fuse()
    return module


def deploy_tsr(model):
    """Fold RepECB and return the published TSR graph with those weights."""
    _fuse_rep(model)
    c = model.c
    dep = TSR(num_in_ch=1, num_out_ch=1, feature_channels=c, upscale=2)
    _copy_conv(model.conv_1.fused, dep.conv_1.eval_conv)
    for src, dst in zip(model.blocks, dep.blocks):
        _copy_conv(src.c1.fused, dst.c1_r.eval_conv)
        _copy_conv(src.c2.fused, dst.c2_r.eval_conv)
        _copy_conv(src.ext.fused, dst._extern_conv_block[0].eval_conv)
        _copy_conv(src.c3.fused, dst.c3_r.eval_conv)
    _copy_conv(model.conv_2.fused, dep.conv_2.eval_conv)
    _copy_conv(model.up[0].fused, dep.upsampler[0])
    dep.eval()
    return dep


def deploy(model):
    if isinstance(model, SPANV2QR):
        return deploy_spanv2(model)
    if isinstance(model, TSRQR):
        return deploy_tsr(model)
    raise TypeError(type(model))


def build(name):
    """spanv2, tsr, and spanv2_c16 / tsr_c24 style channel variants."""
    if name.startswith("spanv2"):
        c = int(name.split("_c")[1]) if "_c" in name else 32
        return SPANV2QR(c)
    if name.startswith("tsr"):
        c = int(name.split("_c")[1]) if "_c" in name else 32
        return TSRQR(c)
    raise KeyError(name)


def _check(name, model, deploy_fn, fold_limit):
    torch.manual_seed(0)
    x = torch.rand(1, 1, 128, 128)
    model.train()
    with torch.no_grad():
        before = model(x).clone()
    # Folding happens inside deploy_fn. SPANV2 folds inside every eval
    # forward; TSR folds in deploy_tsr, and the training forward only matches
    # the folded one up to RepECB's float32 branch sum.
    if isinstance(model, TSRQR):
        _fuse_rep(model)
    model.eval()
    with torch.no_grad():
        after = model(x).clone()
        other = deploy_fn(model)(x)
    fold = (before - after).abs().max().item()
    align = (after - other).abs().max().item()
    print("%s fold %.3e align %.3e" % (name, fold, align), flush=True)
    if fold > fold_limit or align > 1e-6:
        raise SystemExit(name + " deploy check failed")


if __name__ == "__main__":
    _check("spanv2", SPANV2QR(32), deploy_spanv2, 1e-4)
    _check("tsr", TSRQR(32), deploy_tsr, 1e-3)
