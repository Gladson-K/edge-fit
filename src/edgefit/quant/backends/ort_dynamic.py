"""Dynamic weight quantization using ONNX Runtime."""
from .common import check_model, ensure_parent, quant_type, require_ort
from ..registry import QuantError


def quantize(input_path, output_path, weights: str = "int8", per_channel: bool = True, **_) -> dict:
    require_ort()
    from onnxruntime.quantization import quantize_dynamic

    ensure_parent(output_path)
    try:
        quantize_dynamic(
            str(input_path),
            str(output_path),
            weight_type=quant_type(weights),
            per_channel=per_channel,
        )
    except Exception as e:
        raise QuantError(f"Dynamic quantization failed: {e}")
    check_model(output_path)
    return {"calibration": "none", "notes": "weights quantized; activation scales computed at runtime"}
