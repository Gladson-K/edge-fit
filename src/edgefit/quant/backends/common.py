"""Shared helpers for quantization backends."""
from pathlib import Path

from ..registry import QuantError

QUANT_TYPES = {
    "int8": "QInt8",
    "uint8": "QUInt8",
    "int16": "QInt16",
    "uint16": "QUInt16",
    "int4": "QInt4",
    "uint4": "QUInt4",
    "fp8": "QFLOAT8E4M3FN",
}


def require_ort():
    try:
        import onnxruntime.quantization  # noqa: F401
        return True
    except ImportError:
        raise QuantError("onnxruntime is required: pip install 'edgefit[quant]'")


def check_model(path) -> None:
    import onnx
    try:
        model = onnx.load(str(path), load_external_data=False)
        onnx.checker.check_model(model)
    except Exception as e:
        raise QuantError(f"Quantized model failed ONNX validation: {e}")


def model_op_types(model_path) -> set:
    import onnx
    m = onnx.load(str(model_path), load_external_data=False)
    return {n.op_type for n in m.graph.node if not n.domain or n.domain in ("ai.onnx", "")}


def quant_type(name: str):
    from onnxruntime.quantization import QuantType
    if name not in QUANT_TYPES:
        raise QuantError(f"Unsupported quant type '{name}'")
    return getattr(QuantType, QUANT_TYPES[name])


def ensure_parent(path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
