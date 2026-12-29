"""StrandNet: a compact U-Net written from scratch for in-browser use.

Input channels (NCHW, all scaled to roughly -1..1 or 0..1):
    0-2  camera RGB with the hair/beard area hidden
    3    hidden-area mask
    4-6  target hair colour, inside the 3D guide only
    7    guide depth
    8-9  guide strand direction (x, y)

Output channels:
    0-2  painted RGB
    3    blend weight

Design notes
------------
* No normalisation layers. They add work at run time and are a known source of
  blotchy artefacts in image restoration networks.
* Down-sampling uses strided convolutions whose kernel equals the stride, so
  every input pixel is read exactly once.
* Only ops with well-supported WebGPU kernels are used: Conv, Relu, Resize,
  Add, Concat, DepthToSpace and Sigmoid.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

IN_CHANNELS = 10
OUT_CHANNELS = 4

BlockKind = Literal["conv", "mobile"]


class ConvBlock(nn.Module):
    """Plain residual block. More arithmetic, but GPU-friendly memory access."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.a = nn.Conv2d(width, width, 3, padding=1)
        self.b = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.b(F.relu(self.a(x)))


class MobileBlock(nn.Module):
    """Inverted residual block, as used by MobileNetV2. Far less arithmetic."""

    def __init__(self, width: int, expand: int = 3) -> None:
        super().__init__()
        hidden = width * expand
        self.up = nn.Conv2d(width, hidden, 1)
        self.depthwise = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.down = nn.Conv2d(hidden, width, 1)

    def forward(self, x: Tensor) -> Tensor:
        y = F.relu(self.up(x))
        y = F.relu(self.depthwise(y))
        return x + self.down(y)


# Widths at 1/4, 1/8, 1/16 and 1/32 scale, and blocks per encoder stage.
CONFIGS: dict[BlockKind, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "conv": ((32, 56, 96, 144), (1, 2, 2, 3)),
    "mobile": ((40, 72, 128, 208), (1, 2, 3, 4)),
}


class StrandNet(nn.Module):
    def __init__(self, kind: BlockKind = "mobile", detail_width: int = 16) -> None:
        super().__init__()
        self.kind = kind
        widths, depths = CONFIGS[kind]
        block = ConvBlock if kind == "conv" else MobileBlock

        # A shallow half-resolution path keeps fine texture out of the bottleneck.
        self.detail = nn.Conv2d(IN_CHANNELS, detail_width, 2, stride=2)
        self.stem = nn.Conv2d(IN_CHANNELS, widths[0], 4, stride=4)

        self.encoder = nn.ModuleList(
            nn.Sequential(*(block(w) for _ in range(d)))
            for w, d in zip(widths, depths, strict=True)
        )
        self.downs = nn.ModuleList(
            nn.Conv2d(a, b, 2, stride=2) for a, b in zip(widths, widths[1:])
        )
        self.laterals = nn.ModuleList(
            nn.Conv2d(b, a, 1) for a, b in zip(widths, widths[1:])
        )
        self.decoder = nn.ModuleList(block(w) for w in widths[:-1])

        self.to_detail = nn.Conv2d(widths[0], detail_width, 1)
        self.fuse = nn.Conv2d(detail_width * 2, detail_width, 3, padding=1)
        self.head = nn.Conv2d(detail_width, OUT_CHANNELS * 4, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        fine = F.relu(self.detail(x))
        y = F.relu(self.stem(x))

        skips: list[Tensor] = []
        for i, stage in enumerate(self.encoder):
            y = stage(y)
            if i < len(self.downs):
                skips.append(y)
                y = F.relu(self.downs[i](y))

        for i in reversed(range(len(self.laterals))):
            y = F.interpolate(self.laterals[i](y), scale_factor=2.0, mode="nearest")
            y = self.decoder[i](y + skips[i])

        y = F.interpolate(self.to_detail(y), scale_factor=2.0, mode="nearest")
        y = F.relu(self.fuse(torch.cat([y, fine], dim=1)))
        return torch.sigmoid(F.pixel_shuffle(self.head(y), 2))


@torch.no_grad()
def count_macs(model: nn.Module, size: int) -> int:
    """Multiply-accumulates for one frame, counting convolutions only."""
    total = 0

    def hook(m: nn.Conv2d, _inputs: tuple[Tensor, ...], out: Tensor) -> None:
        nonlocal total
        kh, kw = m.kernel_size
        per_pixel = kh * kw * m.in_channels // m.groups * m.out_channels
        total += per_pixel * out.shape[-1] * out.shape[-2]

    handles = [
        m.register_forward_hook(hook) for m in model.modules() if isinstance(m, nn.Conv2d)
    ]
    try:
        param = next(model.parameters())
        model(torch.zeros(1, IN_CHANNELS, size, size, dtype=param.dtype))
    finally:
        for h in handles:
            h.remove()
    return total
