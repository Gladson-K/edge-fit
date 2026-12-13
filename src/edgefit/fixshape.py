"""Pin dynamic input shapes and re-run shape inference."""
from typing import Dict, List, Optional

from onnx import shape_inference

from .analyzer import ModelError, load_model


def parse_shape_arg(s: str):
    if "=" not in s:
        raise ModelError(f"Bad --shape '{s}': expected name=1,3,224,224")
    name, dims = s.split("=", 1)
    try:
        vals = [int(x) for x in dims.split(",") if x.strip()]
    except ValueError:
        raise ModelError(f"Bad --shape '{s}': dimensions must be integers")
    if not vals or any(v <= 0 for v in vals):
        raise ModelError(f"Bad --shape '{s}': dimensions must be positive")
    return name.strip(), vals


def fix_shapes(in_path, out_path, shapes: Dict[str, List[int]], batch: Optional[int] = None) -> int:
    """Returns the number of input dims that were pinned."""
    import onnx
    model, _ = load_model(in_path)
    g = model.graph
    init = {i.name for i in g.initializer}
    inputs = {i.name: i for i in g.input if i.name not in init}
    for name in shapes:
        if name not in inputs:
            raise ModelError(f"No such model input: '{name}'. Inputs: {', '.join(inputs) or '(none)'}")
    pinned = 0
    for name, vi in inputs.items():
        dims = vi.type.tensor_type.shape.dim
        if name in shapes:
            vals = shapes[name]
            if len(dims) and len(vals) != len(dims):
                raise ModelError(f"Rank mismatch for '{name}': model has {len(dims)}, --shape has {len(vals)}")
            pinned += sum(1 for d in dims if not (d.HasField("dim_value") and d.dim_value > 0)) if len(dims) else len(vals)
            del vi.type.tensor_type.shape.dim[:]
            for v in vals:
                vi.type.tensor_type.shape.dim.add().dim_value = v
        elif batch is not None and len(dims) and not (dims[0].HasField("dim_value") and dims[0].dim_value > 0):
            dims[0].dim_value = batch
            pinned += 1
    del g.value_info[:]
    for o in g.output:
        o.type.tensor_type.ClearField("shape")
    try:
        model = shape_inference.infer_shapes(model)
    except Exception as e:
        raise ModelError(f"Shape inference failed after pinning: {e}")
    onnx.save(model, str(out_path))
    return pinned
