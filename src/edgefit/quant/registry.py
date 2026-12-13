"""Quantization method registry and runtime capability probing."""
from dataclasses import asdict, dataclass
from typing import List


class QuantError(Exception):
    pass


@dataclass(frozen=True)
class QuantMethod:
    id: str
    label: str
    weights: str
    activations: str
    needs_calibration: bool
    stability: str  # stable | experimental | planned
    backend: str
    notes: str = ""

    def available(self) -> bool:
        if self.stability == "planned":
            return False
        if self.backend in {"ort_static", "ort_dynamic", "mixed"}:
            return _ort_available()
        if self.backend == "fp16":
            return _occ_available()
        if self.backend == "passthrough":
            return True
        if self.backend == "smoothquant":
            return False
        return False

    def reason(self) -> str:
        if self.stability == "planned":
            return self.notes or "planned for a later release"
        if self.backend in {"ort_static", "ort_dynamic", "mixed"} and not _ort_available():
            return "install the optional 'quant' extra (onnxruntime)"
        if self.backend == "fp16" and not _occ_available():
            return "install the optional 'quant' extra (onnxconverter-common)"
        if self.backend == "smoothquant":
            return self.notes or "experimental backend not enabled"
        return ""

    def as_dict(self) -> dict:
        d = asdict(self)
        d["available"] = self.available()
        d["reason"] = self.reason()
        return d


METHODS: List[QuantMethod] = [
    QuantMethod("fp32", "FP32 passthrough (no quantization)", "fp32", "fp32", False, "stable", "passthrough",
                "Baseline; validates and copies the model"),
    QuantMethod("fp16", "FP16 conversion", "fp16", "fp16", False, "stable", "fp16",
                "Converts float tensors to fp16; best on GPU/NPU"),
    QuantMethod("w8a8", "W8A8 static QDQ (int8 weights + int8 activations)", "int8", "int8", True,
                "stable", "ort_static", "Recommended default for CPUs/NPUs"),
    QuantMethod("w8a8-op", "W8A8 static QOperator (int8/int8)", "int8", "int8", True, "stable", "ort_static",
                "Older QOperator format for legacy runtimes"),
    QuantMethod("w8a8-dyn", "W8A8 dynamic (int8 weights, runtime activation scales)", "int8", "dynamic",
                False, "stable", "ort_dynamic", "No calibration data needed"),
    QuantMethod("w8a16", "W8A16 (int8 weights + int16 activations)", "int8", "int16", True, "experimental",
                "ort_static", "BLEX/16-bit activation runtimes; requires opset >= 21 or com.microsoft domain"),
    QuantMethod("w4a16", "W4A16 (int4 weights + int16 activations)", "int4", "int16", True, "experimental",
                "ort_static", "Aggressive size reduction; accuracy risk"),
    QuantMethod("w4a8", "W4A8 (int4 weights + int8 activations)", "int4", "int8", True, "experimental",
                "ort_static", "Weight-only int4 with int8 activations"),
    QuantMethod("w16a16", "W16A16 (int16 weights + int16 activations)", "int16", "int16", True, "experimental",
                "ort_static", "Higher precision fixed point"),
    QuantMethod("fp8", "FP8 E4M3 (weights + activations)", "fp8", "fp8", True, "experimental", "ort_static",
                "Requires Distribution calibration; limited runtime support"),
    QuantMethod("mixed", "Mixed precision (int8 + keep fragile ops float)", "int8", "int8", True, "stable",
                "mixed", "Excludes profile fragile ops from quantization"),
    QuantMethod("smoothquant", "SmoothQuant W8A8 (transformer activation smoothing)", "int8", "int8", True,
                "planned", "smoothquant", "Planned for quantizer 0.4"),
    QuantMethod("qdq", "QDQ passthrough (validate an already-quantized model)", "as-is", "as-is", False,
                "stable", "passthrough", "Checks an existing QDQ model without re-quantizing"),
]

_BY_ID = {m.id: m for m in METHODS}


def _ort_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def _occ_available() -> bool:
    try:
        import onnxconverter_common  # noqa: F401
        return True
    except ImportError:
        return False


def get_method(method_id: str) -> QuantMethod:
    try:
        return _BY_ID[method_id]
    except KeyError:
        raise QuantError(
            f"Unknown quantization method '{method_id}'. Available: {', '.join(m.id for m in METHODS)}"
        )


def available_methods() -> List[QuantMethod]:
    return [m for m in METHODS if m.available()]


def all_methods() -> List[QuantMethod]:
    return list(METHODS)


def capability_matrix() -> List[dict]:
    return [m.as_dict() for m in METHODS]


def resolve_default_method() -> str:
    return "w8a8" if _ort_available() else "fp32"


def require_method(method_id: str) -> QuantMethod:
    m = get_method(method_id)
    if not m.available():
        raise QuantError(f"Method '{m.id}' is unavailable: {m.reason()}")
    return m
