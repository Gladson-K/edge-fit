"""Selective/mixed precision: quantize everything except fragile ops."""
from .common import model_op_types
from .ort_static import quantize as static_quantize

DEFAULT_FRAGILE = {
    "Softmax", "Exp", "Pow", "Sqrt", "Div", "Log", "ReduceMean", "Tanh",
    "LayerNormalization", "Erf", "Gelu", "Sigmoid",
}


def quantize(input_path, output_path, profile=None, **kwargs) -> dict:
    fragile = set(getattr(profile, "fragile_ops", []) or []) | DEFAULT_FRAGILE
    ops = model_op_types(input_path)
    quantizable = sorted(ops - fragile)
    nodes_to_exclude = kwargs.pop("nodes_to_exclude", None)
    meta = static_quantize(
        input_path,
        output_path,
        op_types_to_quantize=quantizable,
        nodes_to_exclude=nodes_to_exclude,
        **kwargs,
    )
    meta["excluded_ops"] = sorted(ops & fragile)
    meta["notes"] = "mixed precision: fragile ops left in float"
    return meta
