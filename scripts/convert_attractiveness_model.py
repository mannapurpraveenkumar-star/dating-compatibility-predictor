"""Convert the SCUT-FBP5500 attractiveness weights (PyTorch .pth) into the ONNX file the app uses.

No PyTorch needed: this reads the .pth file directly and builds the same
ResNet-18 network with the small ``onnx`` package. Run it once:

  1. Download the weights (89.5 MB) in your browser:
       https://huggingface.co/Gustrd/SCUT-FBP5500-PyTorch-Model/resolve/main/resnet18_py3.pth?download=true
  2. Install the onnx package into the project's environment (once):
       .\\.venv\\Scripts\\python.exe -m pip install onnx
  3. Convert:
       .\\.venv\\Scripts\\python.exe scripts\\convert_attractiveness_model.py "C:\\Users\\<you>\\Downloads\\resnet18_py3.pth"
  4. Restart the app. Every person now gets an attractiveness rating (1-5).

WHAT IT BUILDS
  * torchvision's ResNet-18 with one output (``resnet18(num_classes=1)``), the
    architecture the weights were trained with (see the model's README).
  * Batch normalisation is folded into the convolutions (identical results in
    inference, a smaller and faster file).
  * The ImageNet colour normalisation torchvision models are trained with
    (mean 0.485/0.456/0.406, std 0.229/0.224/0.225) is built in, so the app
    sends plain 0-255 RGB pixels at 224 x 224 (see app/features/attractiveness.py).
  * ONNX opset 11, which OpenCV 4.10 reads.

Weights: SCUT-FBP5500 (Liang et al., ICPR 2018), converted to PyTorch by
Gustrd. For non-commercial research only.
"""

from __future__ import annotations

import argparse
import io
import pickle
import re
import struct
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models" / "attractiveness_resnet18.onnx"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
BN_EPS = 1e-5

_DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
           "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
           "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_}


# ---------------------------------------------------------------------------
# Reading a PyTorch .pth file without PyTorch
# ---------------------------------------------------------------------------
class _StorageType:
    def __init__(self, name):
        self.dtype = np.dtype(_DTYPES[name])


def _numpy_scalar(dtype, data=None):
    """Rebuild a NumPy number saved in the file (e.g. a training score)."""
    if data is None:
        return dtype.type()
    if isinstance(data, str):
        data = data.encode("latin1")
    return np.frombuffer(data, dtype=dtype)[0]


def _encode(text, encoding="latin1"):
    """Python 2 era pickles store bytes this way."""
    return text.encode(encoding)


def _rebuild_tensor(storage, offset, size, stride, *_):
    data, dtype = storage
    flat = np.frombuffer(data, dtype=dtype)
    if not size:
        return flat[offset:offset + 1].reshape(()).copy()
    item = flat.itemsize
    return np.lib.stride_tricks.as_strided(flat[offset:], shape=tuple(size),
                                           strides=tuple(s * item for s in stride)).copy()


class _Unpickler(pickle.Unpickler):
    """Unpickles a PyTorch state dict into NumPy arrays, refusing any other object."""

    def __init__(self, f, load_storage, build_tensors: bool = True):
        super().__init__(f, encoding="latin1")
        self._load_storage = load_storage
        self._build = build_tensors

    def find_class(self, module, name):
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor if self._build else (lambda *a: None)
        if module == "torch._utils" and name == "_rebuild_parameter":
            return lambda data, *_: data
        if module == "torch" and name in _DTYPES:
            return _StorageType(name)
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        # Extra values saved next to the weights, such as an epoch or a score.
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "scalar":
            return _numpy_scalar
        if module == "numpy" and name == "dtype":
            return np.dtype
        if module == "_codecs" and name == "encode":
            return _encode
        raise pickle.UnpicklingError(f"unexpected object in weights file: {module}.{name}")

    def persistent_load(self, pid):
        return self._load_storage(pid)


def load_state_dict(path: Path) -> dict[str, np.ndarray]:
    """The weights from a .pth file (see load_object and find_weights)."""
    return find_weights(load_object(path))


def load_object(path: Path):
    """Read everything in a .pth file, in either PyTorch format (zip, or the older legacy one)."""
    raw = path.read_bytes()
    if zipfile.is_zipfile(io.BytesIO(raw)):
        zf = zipfile.ZipFile(io.BytesIO(raw))
        pkl = next(n for n in zf.namelist() if n.endswith("data.pkl"))
        prefix = pkl[: -len("data.pkl")]

        def load(pid):                      # ('storage', type, key, location, numel)
            return zf.read(f"{prefix}data/{pid[2]}"), pid[1].dtype

        return _Unpickler(io.BytesIO(zf.read(pkl)), load).load()

    # Legacy: magic number, protocol, system info, the state dict, storage keys,
    # then each storage as an 8-byte element count followed by its raw bytes.
    # The bytes come AFTER the state dict, so read it twice: once to find the
    # storages, then again to build the arrays from their bytes.
    f = io.BytesIO(raw)
    for _ in range(3):
        pickle.load(f, encoding="latin1")
    start = f.tell()
    dtypes: dict[str, np.dtype] = {}

    def note(pid):
        dtypes[pid[2]] = pid[1].dtype
        return None
    _Unpickler(f, note, build_tensors=False).load()
    data = {}
    for key in pickle.load(f, encoding="latin1"):
        count = struct.unpack("<q", f.read(8))[0]
        data[key] = f.read(count * dtypes[key].itemsize)
    f.seek(start)
    return _Unpickler(f, lambda pid: (data[pid[2]], dtypes[pid[2]])).load()


def describe(obj, indent: str = "", limit: int = 12) -> None:
    """Print what a .pth file holds: keys, array shapes and other values."""
    if isinstance(obj, dict):
        print(f"{indent}dict with {len(obj)} entries:")
        for i, (k, v) in enumerate(obj.items()):
            if i == limit:
                print(f"{indent}  ... and {len(obj) - limit} more")
                break
            if isinstance(v, np.ndarray):
                print(f"{indent}  {k}: array {list(v.shape)}")
            elif isinstance(v, (dict, list, tuple)):
                print(f"{indent}  {k}:")
                describe(v, indent + "    ", limit)
            else:
                print(f"{indent}  {k}: {type(v).__name__} {str(v)[:60]}")
        arrays = [k for k, v in obj.items() if isinstance(v, np.ndarray)]
        if len(arrays) > limit:
            print(f"{indent}  last keys: " + ", ".join(f"{k} {list(obj[k].shape)}" for k in arrays[-4:]))
    elif isinstance(obj, (list, tuple)):
        print(f"{indent}{type(obj).__name__} of {len(obj)} items")
        for v in obj[:limit]:
            describe(v, indent + "  ", limit)
    elif isinstance(obj, np.ndarray):
        print(f"{indent}array {list(obj.shape)}")
    else:
        print(f"{indent}{type(obj).__name__} {str(obj)[:60]}")


def standard_names(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Translate other ResNet-18 naming styles to torchvision's.

    * "module.xxx"                     (saved from nn.DataParallel)  -> "xxx"
    * "group1.conv1", "layer1.0.group1.bn2" (the SCUT-FBP5500 authors'
      own ResNet code, which wraps layers in a "group1" block)      -> "conv1", "layer1.0.bn2"
    * "group2.fullyconnected"          (the same code's final layer) -> "fc"
    """
    out = {}
    for key, value in state.items():
        key = key[len("module."):] if key.startswith("module.") else key
        key = key.replace("group2.fullyconnected.", "fc.")
        key = re.sub(r"(^|\.)group1\.", r"\1", key)
        out[key] = value
    return out


def downsample_names(state: dict[str, np.ndarray], block: str) -> tuple[str, str] | None:
    """The shortcut's conv and batch-norm prefixes in a block, whatever they are called."""
    keys = [k for k in state if k.startswith(f"{block}.downsample.")]
    conv = next((k[: -len(".weight")] for k in keys if k.endswith(".weight") and state[k].ndim == 4), None)
    bn = next((k[: -len(".running_mean")] for k in keys if k.endswith(".running_mean")), None)
    return (conv, bn) if conv and bn else None


def find_weights(obj) -> dict[str, np.ndarray]:
    """The file may hold the weights directly, or a checkpoint such as
    {"state_dict": weights, "epoch": 10, "best_score": 0.89}: find the weights."""
    if isinstance(obj, dict):
        arrays = {k: v for k, v in obj.items() if isinstance(v, np.ndarray)}
        if any(k.endswith("conv1.weight") for k in arrays):
            return arrays
        for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
            if isinstance(obj.get(key), dict):
                return find_weights(obj[key])
        for value in obj.values():
            if isinstance(value, dict):
                found = find_weights(value)
                if found:
                    return found
    return {}


# ---------------------------------------------------------------------------
# Building ResNet-18 as ONNX
# ---------------------------------------------------------------------------
def build_onnx(state: dict[str, np.ndarray], normalise: bool = True):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    state = standard_names(state)
    nodes, inits = [], []

    def const(name, array):
        inits.append(numpy_helper.from_array(np.asarray(array, np.float32), name))
        return name

    def conv_bn(x, conv, bn, stride, pad, out):
        w = state[f"{conv}.weight"].astype(np.float32)
        gamma, beta = state[f"{bn}.weight"], state[f"{bn}.bias"]
        mean, var = state[f"{bn}.running_mean"], state[f"{bn}.running_var"]
        scale = gamma / np.sqrt(var + BN_EPS)
        wf = w * scale[:, None, None, None]
        bf = beta - mean * scale
        k = w.shape[2]
        nodes.append(helper.make_node("Conv", [x, const(f"{out}_w", wf), const(f"{out}_b", bf)], [out],
                                      kernel_shape=[k, k], strides=[stride, stride], pads=[pad] * 4))
        return out

    def relu(x, out):
        nodes.append(helper.make_node("Relu", [x], [out]))
        return out

    x = "input"
    if normalise:   # 0-255 RGB -> ImageNet-normalised: (x/255 - mean)/std = x*a + b
        a = (1.0 / (255.0 * STD)).reshape(1, 3, 1, 1)
        b = (-MEAN / STD).reshape(1, 3, 1, 1)
        nodes.append(helper.make_node("Mul", [x, const("norm_a", a)], ["scaled"]))
        nodes.append(helper.make_node("Add", ["scaled", const("norm_b", b)], ["normalised"]))
        x = "normalised"

    x = relu(conv_bn(x, "conv1", "bn1", 2, 3, "stem_conv"), "stem_relu")
    nodes.append(helper.make_node("MaxPool", [x], ["stem_pool"], kernel_shape=[3, 3], strides=[2, 2], pads=[1] * 4))
    x = "stem_pool"
    for layer in range(1, 5):
        for block in range(2):
            p = f"layer{layer}.{block}"
            stride = 2 if layer > 1 and block == 0 else 1
            h = relu(conv_bn(x, f"{p}.conv1", f"{p}.bn1", stride, 1, f"{p}_c1"), f"{p}_r1")
            h = conv_bn(h, f"{p}.conv2", f"{p}.bn2", 1, 1, f"{p}_c2")
            down = downsample_names(state, p)
            if down is None and (stride != 1 or state[f"{p}.conv1.weight"].shape[1] != state[f"{p}.conv2.weight"].shape[0]):
                raise ValueError(f"{p} needs a shortcut conv but none was found in the file")
            shortcut = conv_bn(x, down[0], down[1], stride, 0, f"{p}_down") if down else x
            nodes.append(helper.make_node("Add", [h, shortcut], [f"{p}_sum"]))
            x = relu(f"{p}_sum", f"{p}_out")
    nodes.append(helper.make_node("GlobalAveragePool", [x], ["pooled"]))
    nodes.append(helper.make_node("Flatten", ["pooled"], ["flat"], axis=1))
    nodes.append(helper.make_node("Gemm", ["flat", const("fc_w", state["fc.weight"]), const("fc_b", state["fc.bias"])],
                                  ["rating"], transB=1))
    graph = helper.make_graph(nodes, "scut_fbp5500_resnet18",
                              [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 224, 224])],
                              [helper.make_tensor_value_info("rating", TensorProto.FLOAT, [1, 1])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], producer_name="the-dating-game")
    model.ir_version = 6
    onnx.checker.check_model(model)
    return model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", type=Path, help="path to resnet18_py3.pth")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--no-normalise", action="store_true", help="do not build in ImageNet normalisation")
    ap.add_argument("--inspect", action="store_true", help="only print what the .pth file contains")
    args = ap.parse_args()
    try:
        import onnx  # noqa: F401
    except ImportError:
        print("The onnx package is missing. Install it with:  .\\.venv\\Scripts\\python.exe -m pip install onnx")
        return 1
    if not args.weights.is_file():
        print(f"File not found: {args.weights}")
        return 1

    if args.inspect:
        describe(load_object(args.weights))
        return 0
    state = standard_names(load_state_dict(args.weights))
    fc = state.get("fc.weight")
    if fc is None or fc.shape[0] != 1 or "conv1.weight" not in state:
        print("This file doesn't look like ResNet-18 with one output (resnet18(num_classes=1)).")
        print("Here is what it contains; please send this to whoever is helping you:\n")
        describe(load_object(args.weights))
        return 1
    model = build_onnx(state, normalise=not args.no_normalise)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(model.SerializeToString())
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB). Restart the app to use it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
