"""Extract facts from an ONNX model: ops, params, shapes, dtypes, MACs."""
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

try:
    import onnx
    from onnx import TensorProto, shape_inference
except ImportError:  # pragma: no cover
    onnx = None


class ModelError(Exception):
    pass


@dataclass
class TensorInfo:
    name: str
    dtype: str
    shape: Optional[List[Optional[int]]]  # None = unknown rank; None dim = dynamic

    @property
    def dynamic(self) -> bool:
        return self.shape is None or any(d is None for d in self.shape)

    def shape_str(self) -> str:
        if self.shape is None:
            return "?"
        return "[" + ", ".join("?" if d is None else str(d) for d in self.shape) + "]"


@dataclass
class NodeRef:
    label: str
    op: str
    domain: str


@dataclass
class ModelStats:
    path: str
    file_bytes: int
    opset: int
    ir_version: int
    producer: str
    nodes: List[NodeRef] = field(default_factory=list)
    op_counts: Dict[str, int] = field(default_factory=dict)
    params: int = 0
    params_by_dtype: Dict[str, int] = field(default_factory=dict)
    inputs: List[TensorInfo] = field(default_factory=list)
    outputs: List[TensorInfo] = field(default_factory=list)
    ranks: Dict[str, int] = field(default_factory=dict)
    dtype_tensors: Dict[str, List[str]] = field(default_factory=dict)
    macs: int = 0
    macs_unresolved: int = 0
    shapes_inferred: bool = True


def _dims(vi_type) -> Optional[List[Optional[int]]]:
    if not vi_type.HasField("tensor_type") or not vi_type.tensor_type.HasField("shape"):
        return None
    out = []
    for d in vi_type.tensor_type.shape.dim:
        out.append(d.dim_value if d.HasField("dim_value") and d.dim_value > 0 else None)
    return out


def _dtype(elem_type: int) -> str:
    try:
        return TensorProto.DataType.Name(elem_type)
    except ValueError:
        return f"UNKNOWN({elem_type})"


def _numel(shape) -> Optional[int]:
    if shape is None:
        return None
    return math.prod(d or 1 for d in shape)  # dynamic dims assumed = 1


def load_model(path):
    if onnx is None:
        raise ModelError("The 'onnx' package is required. Install with: pip install onnx")
    p = Path(path)
    if not p.is_file():
        raise ModelError(f"File not found: {path}")
    try:
        # Never follow external-data pointers from untrusted models.
        return onnx.load(str(p), load_external_data=False), p.stat().st_size
    except Exception as e:
        raise ModelError(f"Could not parse '{path}' as ONNX: {e}")


def analyze_model(path) -> ModelStats:
    model, size = load_model(path)
    inferred = True
    try:
        model = shape_inference.infer_shapes(model)
    except Exception:
        inferred = False
    g = model.graph
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 0)
    st = ModelStats(str(path), size, opset, model.ir_version, model.producer_name or "unknown",
                    shapes_inferred=inferred)

    shapes: Dict[str, Optional[List[Optional[int]]]] = {}
    init_names = set()
    for init in g.initializer:
        init_names.add(init.name)
        shapes[init.name] = list(init.dims)
        n = math.prod(init.dims) if len(init.dims) else 1
        dt = _dtype(init.data_type)
        st.params += n
        st.params_by_dtype[dt] = st.params_by_dtype.get(dt, 0) + n
        st.dtype_tensors.setdefault(dt, []).append(init.name)
    for vi in list(g.input) + list(g.output) + list(g.value_info):
        if vi.name not in shapes:
            shapes[vi.name] = _dims(vi.type)
        if vi.type.HasField("tensor_type") and shapes.get(vi.name) is not None:
            st.ranks[vi.name] = len(shapes[vi.name])

    def info(vi):
        tt = vi.type.tensor_type
        return TensorInfo(vi.name, _dtype(tt.elem_type), _dims(vi.type))

    for vi in g.input:
        if vi.name in init_names:
            continue
        ti = info(vi)
        st.inputs.append(ti)
        st.dtype_tensors.setdefault(ti.dtype, []).append(vi.name)
    for vi in g.output:
        ti = info(vi)
        st.outputs.append(ti)
        st.dtype_tensors.setdefault(ti.dtype, []).append(vi.name)

    counts = Counter()
    for i, n in enumerate(g.node):
        domain = n.domain or ""
        op = n.op_type if domain in ("", "ai.onnx") else f"{domain}::{n.op_type}"
        counts[op] += 1
        st.nodes.append(NodeRef(n.name or f"{n.op_type}#{i}", op, domain))
        _count_macs(n, shapes, st)
    st.op_counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return st


def _count_macs(n, shapes, st: ModelStats) -> None:
    if n.op_type not in ("Conv", "ConvTranspose", "Gemm", "MatMul"):
        return
    out = shapes.get(n.output[0])
    a = shapes.get(n.input[0]) if len(n.input) > 0 else None
    b = shapes.get(n.input[1]) if len(n.input) > 1 else None
    try:
        if n.op_type == "Conv":
            if out is None or b is None or len(b) < 2:
                raise ValueError
            st.macs += _numel(out) * (b[1] or 1) * math.prod(d or 1 for d in b[2:])
        elif n.op_type == "ConvTranspose":
            if a is None or b is None or len(b) < 2:
                raise ValueError
            st.macs += _numel(a) * (b[1] or 1) * math.prod(d or 1 for d in b[2:])
        else:  # Gemm / MatMul: out_numel * K
            if out is None or a is None or not a:
                raise ValueError
            k = a[0] if (n.op_type == "Gemm" and any(x.name == "transA" and x.i for x in n.attribute)) else a[-1]
            st.macs += _numel(out) * (k or 1)
    except ValueError:
        st.macs_unresolved += 1
