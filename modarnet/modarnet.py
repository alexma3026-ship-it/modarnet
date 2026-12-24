"""Standalone ModARNet definition, algebraic RepConv fusion, and ONNX export.

Input : 1x1x128x128 grayscale crop in [0, 1]
Output: 1x1x256x256 restored QR probability map in [0, 1]
"""
import argparse
import copy
import torch
import torch.nn as nn


class RepConv(nn.Module):
    """BN-free 3x3 + 1x1 (+ identity when Cin == Cout) training block,
    algebraically fused into a single RKNN-native 3x3 convolution for deploy."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.k3 = nn.Conv2d(cin, cout, 3, padding=1)
        self.k1 = nn.Conv2d(cin, cout, 1)
        self.idt = cin == cout
        self.fused = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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
        del self.k3, self.k1


class ModARNet(nn.Module):
    """Dual-scale INT8-friendly QR restoration network (111.8k train / 102.0k deploy)."""

    def __init__(self, c: int = 32, cm: int = 48):
        super().__init__()
        self.stem = nn.Sequential(RepConv(1, c), nn.ReLU(inplace=True))
        self.down = nn.Sequential(nn.Conv2d(c, cm, 3, stride=2, padding=1), nn.ReLU(inplace=True))
        self.mid = nn.Sequential(*[nn.Sequential(RepConv(cm, cm), nn.ReLU(inplace=True))
                                   for _ in range(3)])
        self.up = nn.Sequential(nn.Conv2d(cm, 4 * c, 1), nn.PixelShuffle(2))
        self.body = nn.Sequential(*[nn.Sequential(RepConv(c, c), nn.ReLU(inplace=True))
                                    for _ in range(2)])
        self.head = nn.Sequential(RepConv(c, 4), nn.PixelShuffle(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.stem(x)
        s = s + self.up(self.mid(self.down(s)))
        return torch.sigmoid(self.head(self.body(s)))


class SingleScaleModARNet(nn.Module):
    """Equal-parameter single-scale ablation counterpart (c=47, 5 full-res blocks)."""

    def __init__(self, c: int = 47, blocks: int = 5):
        super().__init__()
        self.stem = nn.Sequential(RepConv(1, c), nn.ReLU(inplace=True))
        self.body = nn.Sequential(*[nn.Sequential(RepConv(c, c), nn.ReLU(inplace=True))
                                    for _ in range(blocks)])
        self.head = nn.Sequential(RepConv(c, 4), nn.PixelShuffle(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.head(self.body(self.stem(x))))


def fuse_all(model: nn.Module) -> nn.Module:
    for mod in model.modules():
        if isinstance(mod, RepConv):
            mod.fuse()
    model.eval()
    return model


def self_check():
    torch.manual_seed(0)
    x = torch.rand(1, 1, 128, 128)
    for cls in (ModARNet, SingleScaleModARNet):
        m = cls().eval()
        train_p = sum(p.numel() for p in m.parameters())
        with torch.no_grad():
            y_train = m(x)
        mf = fuse_all(copy.deepcopy(m))
        deploy_p = sum(p.numel() for p in mf.parameters())
        with torch.no_grad():
            y_deploy = mf(x)
        max_diff = (y_train - y_deploy).abs().max().item()
        print(f"{cls.__name__:20s} | train={train_p:6d} | deploy={deploy_p:6d} | "
              f"out={tuple(y_deploy.shape)} | max_fuse_diff={max_diff:.2e}")
        assert max_diff < 1e-5, f"Fusion mismatch: {max_diff}"


def export_onnx(ckpt_path: str, out_path: str):
    m = ModARNet()
    m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    fuse_all(m)
    x = torch.rand(1, 1, 128, 128)
    torch.onnx.export(m, x, out_path, input_names=["input"], output_names=["output"], opset_version=12)
    print(f"Exported fused ONNX -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="Verify param counts and exact RepConv fusion")
    ap.add_argument("--ckpt", default=None, help="PyTorch checkpoint to fuse and export")
    ap.add_argument("--out", default="modarnet_deploy.onnx", help="Output ONNX path")
    args = ap.parse_args()
    if args.check or not args.ckpt:
        self_check()
    if args.ckpt:
        export_onnx(args.ckpt, args.out)
