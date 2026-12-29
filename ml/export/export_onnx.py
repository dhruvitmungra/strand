"""Export StrandNet to ONNX for the browser and write a checksummed manifest.

Phase 0 exports *untrained* weights: speed depends on the network's shape, not
on what it has learned, so this answers "is it fast enough?" before any
training time is spent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import Tensor, nn

from strand import IN_CHANNELS, OUT_CHANNELS, StrandNet, count_macs

SIZES = (256, 384, 512)
KINDS = ("mobile", "conv")
OPSET = 18


class HalfPrecision(nn.Module):
    """Run in 16-bit floats but keep 32-bit inputs and outputs."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net.half()

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x.half()).float()


def export_one(net: nn.Module, size: int, path: Path) -> None:
    dummy = torch.zeros(1, IN_CHANNELS, size, size)
    torch.onnx.export(
        net.eval(),
        (dummy,),
        str(path),
        input_names=["input"],
        output_names=["output"],
        opset_version=OPSET,
        dynamo=True,
        external_data=False,
        optimize=True,
    )
    onnx.checker.check_model(str(path))


def check_one(path: Path, size: int, reference: nn.Module | None) -> None:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(-1, 1, (1, IN_CHANNELS, size, size)).astype(np.float32)
    (y,) = session.run(["output"], {"input": x})
    assert y.shape == (1, OUT_CHANNELS, size, size), y.shape
    assert np.isfinite(y).all(), "non-finite output"
    if reference is not None:
        with torch.no_grad():
            expected = reference(torch.from_numpy(x)).numpy()
        gap = float(np.abs(expected - y).max())
        assert gap < 1e-3, f"ONNX differs from PyTorch by {gap}"


def export_anchor(path: Path) -> None:
    """A one-operation model. The web app keeps it loaded to hold the GPU device."""
    shape = [1, 1, 8, 8]
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Relu", ["input"], ["output"])],
        "anchor",
        [onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, shape)],
        [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, shape)],
    )
    opset = onnx.helper.make_opsetid("", OPSET)
    model = onnx.helper.make_model(graph, opset_imports=[opset], ir_version=10)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    models = []
    for kind in KINDS:
        for size in SIZES:
            for precision in ("fp16", "fp32"):
                torch.manual_seed(0)
                net = StrandNet(kind).eval()
                macs = count_macs(net, size)
                params = sum(p.numel() for p in net.parameters())
                path = args.out / f"strand-{kind}-{size}-{precision}.onnx"
                if precision == "fp16":
                    export_one(HalfPrecision(net), size, path)
                    check_one(path, size, None)
                else:
                    export_one(net, size, path)
                    check_one(path, size, net)
                blob = path.read_bytes()
                models.append(
                    {
                        "id": path.stem,
                        "file": path.name,
                        "kind": kind,
                        "size": size,
                        "precision": precision,
                        "bytes": len(blob),
                        "sha256": hashlib.sha256(blob).hexdigest(),
                        "params": params,
                        "macs": macs,
                    }
                )
                ops = sorted({n.op_type for n in onnx.load(str(path)).graph.node})
                print(
                    f"{path.name:32s} {len(blob) / 1e6:6.2f} MB "
                    f"{params / 1e6:5.2f} M params {macs / 1e9:5.2f} GMACs  {','.join(ops)}"
                )

    export_anchor(args.out / "anchor.onnx")
    manifest = {"version": "0.0.0-untrained", "trained": False, "models": models}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
