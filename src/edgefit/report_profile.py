"""Render profiling reports as text, Markdown or JSON."""
import json
from typing import List, Optional

from .profiling import ProfileReport
from .quant import QuantResult


def _kb(n: int) -> str:
    return f"{n / 1024:.1f} KB" if n < 1024 * 1024 else f"{n / 1048576:.2f} MB"


def _accuracy_line(q: Optional[QuantResult], accuracy: Optional[dict] = None) -> List[str]:
    if accuracy:
        cos = "n/a" if accuracy.get("min_cosine") is None else f"{accuracy['min_cosine']:.6f}"
        return [f"Accuracy vs FP32: min cosine {cos}, mean RMSE {accuracy['mean_rmse']:.6g}, samples {accuracy['samples']}"]
    if not q:
        return []
    if q.accuracy_error:
        return [f"Accuracy: unavailable ({q.accuracy_error})"]
    if not q.accuracy:
        return ["Accuracy: not measured"]
    return _accuracy_line(None, q.accuracy)


def _header(r: ProfileReport, q: Optional[QuantResult], accuracy: Optional[dict] = None) -> List[str]:
    lines = [
        f"Model: {r.model} ({_kb(r.model_size_bytes)})",
        f"Runs: {r.runs} (warmup {r.warmup}) | threads {r.threads} | device: {r.device}",
        f"Latency: {r.wall_ms_mean} ms mean | throughput {r.throughput_per_s}/s | session init {r.session_init_ms} ms",
    ]
    lines += _accuracy_line(q, accuracy)
    return lines


def render_profile_text(r: ProfileReport, q: Optional[QuantResult] = None, top: int = 20, accuracy: Optional[dict] = None) -> str:
    out = ["EdgeFit execution profile", *_header(r, q, accuracy), ""]
    out.append(f"{'LAYER':<34} {'OP':<22} {'DUR_us':>10} {'%':>6} {'PARAMS':>8} S")
    for layer in r.layers[:top]:
        out.append(
            f"{layer.name[:34]:<34} {layer.op[:22]:<22} {layer.dur_us_mean:>10.3f} "
            f"{layer.percent:>6.2f} {layer.params:>8} {'!' if layer.sensitive else ''}"
        )
    if len(r.layers) > top:
        out.append(f"... {len(r.layers) - top} more layers")
    out.append("")
    out.append("Note: host CPU emulation, not target-silicon timing. ! marks quantization-sensitive ops.")
    return "\n".join(out) + "\n"


def render_profile_markdown(r: ProfileReport, q: Optional[QuantResult] = None, top: int = 50, accuracy: Optional[dict] = None) -> str:
    out = ["# EdgeFit execution profile", ""]
    out += [f"- {line}" for line in _header(r, q, accuracy)]
    out += ["", "## Per-layer profile", "",
            "| Layer | Op | Mean us | % | Params | Sensitive | Input → Output |",
            "|---|---|---:|---:|---:|:---:|---|"]
    for layer in r.layers[:top]:
        io = f"{layer.input_shapes} → {layer.output_shapes}" if layer.input_shapes else ""
        out.append(
            f"| `{layer.name}` | {layer.op} | {layer.dur_us_mean:.3f} | {layer.percent:.2f} | "
            f"{layer.params} | {'yes' if layer.sensitive else ''} | {io} |"
        )
    out += ["", "> Host CPU emulation, not target-silicon timing. Quantization-sensitive ops are marked."]
    return "\n".join(out) + "\n"


def render_profile_json(r: ProfileReport, q: Optional[QuantResult] = None, accuracy: Optional[dict] = None) -> str:
    payload = r.to_dict()
    payload["quantization"] = q.to_dict() if q else None
    payload["accuracy"] = accuracy or (q.accuracy if q else None)
    return json.dumps(payload, indent=2)


def _ratio_text(q: QuantResult) -> str:
    if q.compression_ratio >= 1:
        return f"{q.compression_ratio}x smaller"
    return f"{1 / q.compression_ratio:.2f}x larger (quantization metadata on a tiny model)"


def render_quant_text(q: QuantResult) -> str:
    out = [
        f"EdgeFit quantization: {q.method}",
        f"Source: {q.source} ({_kb(q.source_size_bytes)}, sha256 {q.source_sha256[:16]}...)",
        f"Output: {q.output} ({_kb(q.size_bytes)}, {_ratio_text(q)})",
        f"Params: {q.params} | nodes: {q.nodes} | opset: {q.opset} | calibration: {q.calibration}",
    ]
    if q.notes:
        out.append(f"Notes: {q.notes}")
    out += _accuracy_line(q)
    return "\n".join(out) + "\n"


def render_quant_json(q: QuantResult) -> str:
    return json.dumps(q.to_dict(), indent=2)


def render_quant_markdown(q: QuantResult) -> str:
    lines = [
        f"# EdgeFit quantization: `{q.method}`", "",
        f"- Source: `{q.source}` ({_kb(q.source_size_bytes)}, `sha256:{q.source_sha256[:16]}…`)",
        f"- Output: `{q.output}` ({_kb(q.size_bytes)}, {_ratio_text(q)})",
        f"- Params: {q.params} | nodes: {q.nodes} | opset: {q.opset} | calibration: {q.calibration}",
    ]
    if q.notes:
        lines.append(f"- Notes: {q.notes}")
    lines += [f"- {line}" for line in _accuracy_line(q)]
    return "\n".join(lines) + "\n"
