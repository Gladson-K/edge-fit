"""Rule engine: turn model facts + a target profile into scored findings."""
from dataclasses import dataclass, field, asdict
from typing import Dict, List

from .analyzer import ModelStats
from .profiles import Profile

PENALTY = {"error": 12, "warn": 4, "info": 0}
CONTROL_FLOW = {"If", "Loop", "Scan"}
FIX_HINTS = {
    "LayerNormalization": "Decompose into ReduceMean/Sub/Mul/Sqrt/Div, or export with a fused-norm-friendly opset.",
    "Gelu": "Export the tanh-approximate GELU, or decompose into supported ops (Tanh/Mul/Add).",
    "Erf": "Replace the erf-based GELU with the tanh approximation.",
    "Einsum": "Rewrite as MatMul + Transpose/Reshape (most einsum patterns map directly).",
    "NonMaxSuppression": "Move NMS/post-processing out of the graph and run it on the host.",
    "TopK": "Move top-k selection to host post-processing.",
    "Where": "Replace with Mul/Add masking, or precompute the mask on the host.",
    "CumSum": "Precompute on the host or express as a MatMul with a triangular matrix.",
}
CONTROL_FIX = "Unroll the loop/branch at export time (fixed trip count) or move control flow to host code."


@dataclass
class Finding:
    severity: str
    code: str
    title: str
    detail: str = ""
    nodes: List[str] = field(default_factory=list)
    fix: str = ""


@dataclass
class Report:
    model: str
    target: str
    precision: str
    score: int
    verdict: str
    findings: List[Finding]
    summary: Dict

    def to_dict(self):
        d = asdict(self)
        return d


def _nodes_for(stats: ModelStats, op: str) -> List[str]:
    return [n.label for n in stats.nodes if n.op == op][:50]


def evaluate(stats: ModelStats, prof: Profile, model_name: str = "") -> Report:
    f: List[Finding] = []
    supported = set(prof.supported_ops)

    # EF001: unsupported ops (one finding per op type)
    for op, count in stats.op_counts.items():
        if op in supported:
            continue
        base = op.split("::")[-1]
        if "::" in op:
            title, fix = f"Custom-domain op: {op}", "Replace with standard ONNX ops or register a custom kernel."
        elif base in CONTROL_FLOW:
            title, fix = f"Control flow not supported: {op}", CONTROL_FIX
        else:
            title = f"Unsupported op: {op}"
            fix = FIX_HINTS.get(base, "Replace with supported ops, or plan a CPU-fallback partition.")
        f.append(Finding("error", "EF001", title, f"{count} node(s) use '{op}', which '{prof.name}' does not support.",
                         _nodes_for(stats, op), fix))

    # EF002: dynamic shapes
    dyn = [t for t in stats.inputs if t.dynamic]
    if dyn:
        names = [f"{t.name} {t.shape_str()}" for t in dyn]
        f.append(Finding("warn" if prof.allow_dynamic_shapes else "error", "EF002", "Dynamic input shapes",
                         f"Inputs with dynamic dimensions: {', '.join(names)}.",
                         [t.name for t in dyn],
                         "Pin shapes: edgefit fix-shapes in.onnx out.onnx --batch 1 (or --shape name=1,3,224,224)."))

    # EF003: opset
    if stats.opset and not (prof.min_opset <= stats.opset <= prof.max_opset):
        f.append(Finding("warn", "EF003", f"Opset {stats.opset} outside supported range",
                         f"'{prof.name}' supports opsets {prof.min_opset}-{prof.max_opset}.", [],
                         "Re-export (or convert with onnx.version_converter) to an opset in range."))

    # EF004: dtypes
    for dt in prof.unsupported_dtypes:
        if dt in stats.dtype_tensors:
            f.append(Finding("error", "EF004", f"Unsupported data type: {dt}",
                             f"Tensors using {dt}: {len(stats.dtype_tensors[dt])}.",
                             stats.dtype_tensors[dt][:50], f"Cast to a supported type before export (e.g. {dt} -> float32)."))
    io_names = {t.name for t in stats.inputs + stats.outputs}
    for dt in prof.warn_io_dtypes:
        hits = [n for n in stats.dtype_tensors.get(dt, []) if n in io_names]
        if hits:
            f.append(Finding("warn", "EF005", f"{dt} model inputs/outputs",
                             f"Graph I/O using {dt} may need host-side casting on '{prof.name}'.", hits,
                             f"Cast {dt} I/O to int32/float32, or handle on the host."))

    # EF006: model size
    size_mb = stats.params * prof.bytes_per_param / 1048576
    if size_mb > prof.max_model_mb:
        f.append(Finding("error", "EF006", "Model too large for target",
                         f"Weights at {prof.precision} ≈ {size_mb:.1f} MB > limit {prof.max_model_mb:g} MB.", [],
                         "Prune, distill, use a smaller variant, or lower precision (e.g. int4 weights)."))

    # EF007: tensor rank
    big = [n for n, r in stats.ranks.items() if r > prof.max_rank]
    if big:
        f.append(Finding("warn", "EF007", f"Tensors exceed rank {prof.max_rank}",
                         f"{len(big)} tensor(s) have rank > {prof.max_rank}.", big[:50],
                         "Reshape to merge/flatten leading dimensions around heavy ops."))

    # EF008: quantization-fragile ops
    if prof.precision in ("int8", "int4"):
        frag = [op for op in stats.op_counts if op in set(prof.fragile_ops)]
        if frag:
            cnt = sum(stats.op_counts[o] for o in frag)
            f.append(Finding("warn", "EF008", "Quantization-sensitive ops",
                             f"{cnt} node(s) of {', '.join(frag)} commonly lose accuracy at {prof.precision}.",
                             [n.label for n in stats.nodes if n.op in frag][:50],
                             "Calibrate on representative data, keep these ops at higher precision, and verify accuracy."))

    # EF009: attention pattern
    if stats.op_counts.get("Softmax", 0) and stats.op_counts.get("MatMul", 0) >= 2:
        sev_note = f" Quantizing to {prof.precision} is especially risky here." if prof.precision in ("int8", "int4") else ""
        f.append(Finding("info", "EF009", "Attention/transformer pattern detected",
                         "Softmax combined with multiple MatMuls suggests attention blocks." + sev_note, [],
                         "Use mixed precision (softmax/layernorm in higher precision) and test with realistic sequence lengths."))

    # EF010: unresolved shapes
    if not stats.shapes_inferred or stats.macs_unresolved:
        f.append(Finding("info", "EF010", "Compute estimate is partial",
                         f"{stats.macs_unresolved} compute node(s) lacked resolvable shapes"
                         + ("" if stats.shapes_inferred else "; shape inference failed") + ".", [],
                         "Pin input shapes for a complete estimate."))

    # Score & verdict
    score = max(0, 100 - sum(PENALTY[x.severity] for x in f))
    has_err = any(x.severity == "error" for x in f)
    verdict = "blocked" if has_err else ("ready" if score >= 80 else "needs-work")
    order = {"error": 0, "warn": 1, "info": 2}
    f.sort(key=lambda x: (order[x.severity], x.code))

    latency = None
    if stats.macs:
        latency = 2 * stats.macs / (prof.peak_tops * 1e12 * prof.utilization) * 1e3
    summary = {
        "opset": stats.opset, "nodes": len(stats.nodes), "params": stats.params,
        "size_fp32_mb": round(stats.params * 4 / 1048576, 2),
        "size_target_mb": round(size_mb, 2),
        "macs": stats.macs, "macs_unresolved": stats.macs_unresolved,
        "latency_lower_bound_ms": None if latency is None else round(latency, 4),
        "inputs": [{"name": t.name, "dtype": t.dtype, "shape": t.shape_str()} for t in stats.inputs],
        "op_counts": stats.op_counts,
    }
    return Report(model_name or stats.path, prof.name, prof.precision, score, verdict, f, summary)
