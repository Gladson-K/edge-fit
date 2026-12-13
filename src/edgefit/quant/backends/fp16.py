"""FP16 conversion via onnxconverter-common."""
from .common import check_model, ensure_parent
from ..registry import QuantError


def quantize(input_path, output_path, keep_io_types: bool = False, **_) -> dict:
    try:
        import onnx
        from onnxconverter_common import float16
    except ImportError:
        raise QuantError("FP16 conversion requires onnxconverter-common: pip install 'edgefit[quant]'")
    model = onnx.load(str(input_path), load_external_data=False)
    notes = "float16 conversion"
    try:
        converted = float16.convert_float_to_float16(model, keep_io_types=keep_io_types)
    except Exception as e:
        raise QuantError(f"FP16 conversion failed: {e}")
    ensure_parent(output_path)
    onnx.save(converted, str(output_path))
    check_model(output_path)
    return {"calibration": "none", "notes": notes}
