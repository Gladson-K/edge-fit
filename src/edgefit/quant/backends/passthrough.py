"""FP32/QDQ passthrough: validate and copy."""
import shutil

from .common import check_model, ensure_parent


def quantize(input_path, output_path, **_) -> dict:
    ensure_parent(output_path)
    shutil.copyfile(input_path, output_path)
    check_model(output_path)
    return {"calibration": "none", "notes": "copied without modification"}
