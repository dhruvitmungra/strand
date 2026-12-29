import pytest
import torch

from strand import IN_CHANNELS, OUT_CHANNELS, StrandNet, count_macs


@pytest.mark.parametrize("kind", ["mobile", "conv"])
@pytest.mark.parametrize("size", [256, 384])
def test_shape_and_range(kind: str, size: int) -> None:
    net = StrandNet(kind).eval()
    with torch.no_grad():
        y = net(torch.randn(2, IN_CHANNELS, size, size))
    assert y.shape == (2, OUT_CHANNELS, size, size)
    assert 0.0 <= float(y.min()) and float(y.max()) <= 1.0


@pytest.mark.parametrize("kind", ["mobile", "conv"])
def test_fits_download_budget(kind: str) -> None:
    params = sum(p.numel() for p in StrandNet(kind).parameters())
    assert params * 2 < 10_000_000, "half-precision weights must stay under 10 MB"


def test_macs_scale_with_area() -> None:
    net = StrandNet("mobile").eval()
    assert count_macs(net, 512) == 4 * count_macs(net, 256)


@pytest.mark.parametrize("kind", ["mobile", "conv"])
def test_every_weight_receives_gradient(kind: str) -> None:
    net = StrandNet(kind)
    net(torch.randn(1, IN_CHANNELS, 64, 64)).mean().backward()
    missing = [n for n, p in net.named_parameters() if p.grad is None]
    assert missing == []
