"""Static post-training quantization using ONNX Runtime."""
from .common import check_model, ensure_parent, quant_type, require_ort
from ..calibration import build_reader
from ..registry import QuantError


def quantize(
    input_path,
    output_path,
    weights: str = "int8",
    activations: str = "int8",
    quant_format: str = "QDQ",
    calib: str = "random",
    sample_count: int = 8,
    seed: int = 0,
    op_types_to_quantize=None,
    nodes_to_exclude=None,
    per_channel: bool = True,
    **extra,
) -> dict:
    require_ort()
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, quantize_static

    fmt = QuantFormat.QOperator if quant_format.upper() == "QOPERATOR" else QuantFormat.QDQ
    calibrate_method = CalibrationMethod.Distribution if activations == "fp8" else CalibrationMethod.MinMax
    reader, calib_kind = build_reader(input_path, calib, sample_count=sample_count, seed=seed)
    ensure_parent(output_path)
    try:
        quantize_static(
            str(input_path),
            str(output_path),
            reader,
            quant_format=fmt,
            activation_type=quant_type(activations),
            weight_type=quant_type(weights),
            per_channel=per_channel,
            calibrate_method=calibrate_method,
            op_types_to_quantize=op_types_to_quantize,
            nodes_to_exclude=nodes_to_exclude,
            use_external_data_format=False,
        )
    except Exception as e:
        raise QuantError(f"Static quantization failed: {e}")
    check_model(output_path)
    return {
        "calibration": calib_kind if calib_kind != "synthetic-random" else "synthetic-random (not accuracy evidence)",
        "quant_format": "QOperator" if fmt == QuantFormat.QOperator else "QDQ",
        "per_channel": per_channel,
    }
