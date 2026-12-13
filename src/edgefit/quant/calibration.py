"""Calibration data readers for static quantization."""
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    from onnxruntime.quantization import CalibrationDataReader
except ImportError:  # pragma: no cover - allows the core CLI to import without ORT
    class CalibrationDataReader:  # type: ignore
        def get_next(self):
            return None

from .registry import QuantError

_DTYPES = {
    "FLOAT": np.float32,
    "FLOAT16": np.float16,
    "DOUBLE": np.float64,
    "INT64": np.int64,
    "INT32": np.int32,
    "INT16": np.int16,
    "INT8": np.int8,
    "UINT8": np.uint8,
    "BOOL": np.bool_,
}


def _dtype_name(elem: int) -> str:
    from onnx import TensorProto
    try:
        return TensorProto.DataType.Name(elem)
    except ValueError:
        return "FLOAT"


def input_specs(model_path) -> List[Dict]:
    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    inits = {i.name for i in model.graph.initializer}
    specs = []
    for vi in model.graph.input:
        if vi.name in inits:
            continue
        tt = vi.type.tensor_type
        shape = []
        if tt.HasField("shape"):
            for d in tt.shape.dim:
                shape.append(d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else 1)
        else:
            shape = []
        specs.append({"name": vi.name, "dtype": _dtype_name(tt.elem_type), "shape": shape})
    return specs


def random_feeds(specs: List[Dict], seed: int = 0) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    feeds = {}
    for spec in specs:
        np_dtype = _DTYPES.get(spec["dtype"], np.float32)
        if np.issubdtype(np_dtype, np.floating):
            feeds[spec["name"]] = rng.standard_normal(spec["shape"]).astype(np_dtype)
        else:
            feeds[spec["name"]] = rng.integers(0, 2, size=spec["shape"]).astype(np_dtype)
    return feeds


class _ListReader(CalibrationDataReader):
    def __init__(self, samples: List[Dict[str, np.ndarray]]):
        self._samples = samples
        self._i = 0

    def get_next(self):
        if self._i >= len(self._samples):
            return None
        sample = self._samples[self._i]
        self._i += 1
        return sample

    def rewind(self):
        self._i = 0


class RandomCalibrationReader(_ListReader):
    """Synthetic calibration. Convenient, but NOT evidence of real accuracy."""

    def __init__(self, specs: List[Dict], sample_count: int = 8, seed: int = 0):
        samples = [random_feeds(specs, seed + i) for i in range(max(1, sample_count))]
        super().__init__(samples)


class NpzCalibrationReader(_ListReader):
    def __init__(self, path, specs: List[Dict]):
        data = np.load(str(path), allow_pickle=False)
        names = [s["name"] for s in specs]
        if len(names) == 1 and names[0] not in data and len(data.files) == 1:
            name = names[0]
            arrays = {name: data[data.files[0]]}
        else:
            missing = [n for n in names if n not in data]
            if missing:
                raise QuantError(f"Calibration file {path} is missing inputs: {', '.join(missing)}")
            arrays = {n: data[n] for n in names}
        count = max(1, len(next(iter(arrays.values()))))
        samples = []
        for i in range(count):
            samples.append({n: np.asarray(arrays[n])[i] for n in names})
        super().__init__(samples)


class DirectoryCalibrationReader(_ListReader):
    def __init__(self, directory, specs: List[Dict]):
        d = Path(directory)
        arrays = {}
        for spec in specs:
            f = d / f"{spec['name']}.npy"
            if not f.is_file():
                raise QuantError(f"Calibration directory {d} is missing {f.name}")
            arrays[spec["name"]] = np.load(f, allow_pickle=False)
        count = max(1, len(next(iter(arrays.values()))))
        samples = [{n: np.asarray(arrays[n])[i] for n in arrays} for i in range(count)]
        super().__init__(samples)


def build_reader(model_path, calib: Optional[str], sample_count: int = 8, seed: int = 0):
    """Build a CalibrationDataReader from 'random', a .npz file or a directory.

    ``None``/``"none"`` raises for methods that require calibration.
    """
    specs = input_specs(model_path)
    if not calib or calib == "none":
        raise QuantError("This method requires calibration: pass --calib random, a .npz file, or a directory")
    if calib == "random":
        return RandomCalibrationReader(specs, sample_count=sample_count, seed=seed), "synthetic-random"
    p = Path(calib)
    if p.is_dir():
        return DirectoryCalibrationReader(p, specs), "directory"
    if p.suffix.lower() == ".npz":
        return NpzCalibrationReader(p, specs), "npz"
    raise QuantError(f"Unsupported calibration source: {calib} (use random, .npz, or a directory)")
