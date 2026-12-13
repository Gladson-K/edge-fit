"""Quantization engine: source resolution, method dispatch, validation."""
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from ..analyzer import ModelError, analyze_model
from ..sources import ensure_onnx, resolve_source
from .backends import fp16 as fp16_backend
from .backends import mixed as mixed_backend
from .backends import ort_dynamic, ort_static, passthrough
from .registry import QuantError, get_method, require_method

__all__ = ["QuantError", "QuantResult", "quantize", "get_method", "require_method"]

# method id -> backend keyword arguments
_PLAN = {
    "fp32": ("passthrough", {}),
    "qdq": ("passthrough", {}),
    "fp16": ("fp16", {}),
    "w8a8": ("ort_static", {"weights": "int8", "activations": "int8", "quant_format": "QDQ"}),
    "w8a8-op": ("ort_static", {"weights": "int8", "activations": "int8", "quant_format": "QOperator"}),
    "w8a8-dyn": ("ort_dynamic", {"weights": "int8"}),
    "w8a16": ("ort_static", {"weights": "int8", "activations": "int16", "quant_format": "QDQ"}),
    "w4a16": ("ort_static", {"weights": "int4", "activations": "int16", "quant_format": "QDQ"}),
    "w4a8": ("ort_static", {"weights": "int4", "activations": "int8", "quant_format": "QDQ"}),
    "w16a16": ("ort_static", {"weights": "int16", "activations": "int16", "quant_format": "QDQ"}),
    "fp8": ("ort_static", {"weights": "fp8", "activations": "fp8", "quant_format": "QDQ"}),
    "mixed": ("mixed", {"weights": "int8", "activations": "int8", "quant_format": "QDQ"}),
}

_BACKENDS = {
    "passthrough": passthrough.quantize,
    "fp16": fp16_backend.quantize,
    "ort_static": ort_static.quantize,
    "ort_dynamic": ort_dynamic.quantize,
    "mixed": mixed_backend.quantize,
}


@dataclass
class QuantResult:
    method: str
    source: str
    output: str
    source_sha256: str
    source_size_bytes: int
    size_bytes: int
    params: int
    opset: int
    nodes: int
    compression_ratio: float
    calibration: str = "none"
    notes: str = ""
    accuracy: Optional[dict] = None
    accuracy_error: Optional[str] = None
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _default_output(source: Path, method_id: str) -> Path:
    return source.with_name(f"{source.stem}.{method_id}.onnx")


def quantize(
    source: str,
    output: Optional[str] = None,
    method_id: str = "w8a8",
    profile=None,
    calib: str = "random",
    sample_count: int = 8,
    seed: int = 0,
    validate: bool = True,
    allow_download: bool = False,
    sha256: Optional[str] = None,
    max_bytes: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> QuantResult:
    method = require_method(method_id)
    kwargs = {"allow_download": allow_download, "expected_sha256": sha256}
    if max_bytes is not None:
        kwargs["max_bytes"] = max_bytes
    if cache_dir is not None:
        kwargs["cache_dir"] = cache_dir
    src = resolve_source(source, **kwargs)
    onnx_path = ensure_onnx(src)

    out_path = Path(output) if output else _default_output(Path(onnx_path), method.id)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    backend_name, backend_kwargs = _PLAN[method.id]
    backend = _BACKENDS[backend_name]
    call = dict(backend_kwargs)
    call.update({
        "calib": calib,
        "sample_count": sample_count,
        "seed": seed,
        "profile": profile,
    })
    try:
        meta = backend(str(onnx_path), str(out_path), **call) or {}
    except QuantError:
        raise
    except Exception as e:
        raise QuantError(f"Quantization '{method.id}' failed: {e}")

    try:
        stats = analyze_model(out_path)
        params, opset, nodes = stats.params, stats.opset, len(stats.nodes)
    except (ModelError, Exception):
        params, opset, nodes = 0, 0, 0

    source_size = Path(onnx_path).stat().st_size
    size = out_path.stat().st_size
    ratio = (source_size / size) if size else 1.0
    result = QuantResult(
        method=method.id,
        source=str(onnx_path),
        output=str(out_path),
        source_sha256=src.sha256,
        source_size_bytes=source_size,
        size_bytes=size,
        params=params,
        opset=opset,
        nodes=nodes,
        compression_ratio=round(ratio, 3),
        calibration=meta.get("calibration", "none"),
        notes=meta.get("notes", ""),
        details=meta,
    )

    if validate and method.id not in ("fp32", "qdq"):
        try:
            from .validate import evaluate_accuracy
            result.accuracy = evaluate_accuracy(onnx_path, out_path, samples=max(2, min(sample_count, 8)), seed=seed)
        except Exception as e:
            result.accuracy_error = str(e)
    return result
