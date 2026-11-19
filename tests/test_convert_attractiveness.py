"""The attractiveness converter builds a ResNet-18 that OpenCV can run (needs the onnx package)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("onnx")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "convert_attractiveness_model.py"
spec = importlib.util.spec_from_file_location("convert_attractiveness_model", SCRIPT)
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)


def resnet18_state(seed: int = 0) -> dict[str, np.ndarray]:
    """Random weights with exactly torchvision's resnet18(num_classes=1) names and shapes."""
    rng = np.random.default_rng(seed)
    state = {}

    def conv(name, out_c, in_c, k):
        state[f"{name}.weight"] = rng.normal(0, (2 / (in_c * k * k)) ** 0.5, (out_c, in_c, k, k)).astype(np.float32)

    def bn(name, c):
        state[f"{name}.weight"] = rng.uniform(0.5, 1.5, c).astype(np.float32)
        state[f"{name}.bias"] = rng.uniform(-0.2, 0.2, c).astype(np.float32)
        state[f"{name}.running_mean"] = rng.uniform(-0.5, 0.5, c).astype(np.float32)
        state[f"{name}.running_var"] = rng.uniform(0.5, 2.0, c).astype(np.float32)

    conv("conv1", 64, 3, 7); bn("bn1", 64)
    in_c = 64
    for layer, out_c in zip(range(1, 5), (64, 128, 256, 512)):
        for block in range(2):
            p = f"layer{layer}.{block}"
            first = block == 0
            conv(f"{p}.conv1", out_c, in_c if first else out_c, 3); bn(f"{p}.bn1", out_c)
            conv(f"{p}.conv2", out_c, out_c, 3); bn(f"{p}.bn2", out_c)
            if first and layer > 1:
                conv(f"{p}.downsample.0", out_c, in_c, 1); bn(f"{p}.downsample.1", out_c)
        in_c = out_c
    state["fc.weight"] = rng.normal(0, 0.05, (1, 512)).astype(np.float32)
    state["fc.bias"] = np.array([3.0], np.float32)
    return state


def test_converted_model_runs_in_opencv(tmp_path):
    model = convert.build_onnx(resnet18_state())
    path = tmp_path / "attractiveness_resnet18.onnx"
    path.write_bytes(model.SerializeToString())
    net = cv2.dnn.readNetFromONNX(str(path))
    image = np.random.default_rng(1).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    net.setInput(cv2.dnn.blobFromImage(image, 1.0, (224, 224), (0, 0, 0), swapRB=True))
    out = net.forward().ravel()
    assert out.shape == (1,) and np.isfinite(out[0])


def test_normalisation_is_built_in():
    """With normalisation built in, mid-grey pixels are already centred near zero."""
    model = convert.build_onnx(resnet18_state())
    names = [n.op_type for n in model.graph.node[:2]]
    assert names == ["Mul", "Add"]
    plain = convert.build_onnx(resnet18_state(), normalise=False)
    assert plain.graph.node[0].op_type == "Conv"
