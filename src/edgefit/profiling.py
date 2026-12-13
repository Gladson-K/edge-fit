"""Run a model with ONNX Runtime and parse per-layer profiling information."""
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .quant.calibration import input_specs
from .quant.validate import make_inputs

DEFAULT_SENSITIVE = {
    "Softmax", "Exp", "Pow", "Sqrt", "Div", "Log", "ReduceMean", "Tanh",
    "LayerNormalization", "Erf", "Gelu", "Sigmoid",
}


class ProfileError(Exception):
    pass


@dataclass
class LayerProfile:
    name: str
    op: str
    input_shapes: str = ""
    output_shapes: str = ""
    dur_us_mean: float = 0.0
    percent: float = 0.0
    provider: str = ""
    params: int = 0
    sensitive: bool = False

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class ProfileReport:
    model: str
    runs: int
    warmup: int
    threads: int
    wall_ms_mean: float
    throughput_per_s: float
    session_init_ms: float
    model_size_bytes: int
    device: str
    layers: List[LayerProfile] = field(default_factory=list)
    input_shapes: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["layers"] = [x.as_dict() for x in self.layers]
        return d


def _ort():
    try:
        import onnxruntime as ort
        return ort
    except ImportError:
        raise ProfileError("onnxruntime is required for profiling: pip install 'edgefit[quant]'")


def _fmt_entry(entries) -> str:
    if not entries:
        return ""
    parts = []
    for entry in entries:
        if isinstance(entry, dict):
            for dtype, shape in entry.items():
                parts.append(f"{dtype}[{','.join(str(d) for d in shape)}]")
    return " , ".join(parts)


def _parse_events(events: List[dict]) -> tuple:
    node_durs: Dict[str, List[float]] = {}
    node_meta: Dict[str, dict] = {}
    session_init_ms = 0.0
    for ev in events:
        cat = ev.get("cat")
        args = ev.get("args") or {}
        if cat == "Node":
            name = ev.get("name", "?")
            dur = float(ev.get("dur") or 0.0)
            node_durs.setdefault(name, []).append(dur)
            node_meta[name] = {
                "op": args.get("op_name", "?"),
                "provider": args.get("provider", ""),
                "params": int(float(args.get("parameter_size") or 0)),
                "input_shapes": _fmt_entry(args.get("input_type_shape")),
                "output_shapes": _fmt_entry(args.get("output_type_shape")),
            }
        elif cat == "Session" and ev.get("name") == "session_initialization":
            session_init_ms = float(ev.get("dur") or 0.0) / 1000.0
    return node_durs, node_meta, session_init_ms


def profile_model(
    model_path,
    runs: int = 3,
    warmup: int = 1,
    threads: int = 1,
    seed: int = 0,
    providers: Optional[List[str]] = None,
    feeds: Optional[List[Dict[str, np.ndarray]]] = None,
    sensitive_ops=None,
    keep_profile: bool = False,
) -> ProfileReport:
    ort = _ort()
    if not Path(model_path).is_file():
        raise ProfileError(f"Model not found: {model_path}")
    try:
        if feeds is None:
            feeds = make_inputs(model_path, count=max(1, runs), seed=seed)
    except Exception as e:
        raise ProfileError(f"Could not build model inputs: {e}")

    so = ort.SessionOptions()
    so.enable_profiling = True
    so.profile_file_prefix = str(Path(tempfile.gettempdir()) / "edgefit-profile")
    so.intra_op_num_threads = max(1, threads)
    so.inter_op_num_threads = 1
    prof_path = None
    try:
        sess = ort.InferenceSession(str(model_path), so, providers=providers or ["CPUExecutionProvider"])
        specs = input_specs(model_path)
        input_shapes = [f"{s['name']}:{s['dtype']}{s['shape']}" for s in specs]
        for _ in range(max(0, warmup)):
            sess.run(None, feeds[0])
        times = []
        for i in range(max(1, runs)):
            feed = feeds[i % len(feeds)]
            start = time.perf_counter()
            sess.run(None, feed)
            times.append((time.perf_counter() - start) * 1000.0)
        prof_path = sess.end_profiling()
    except Exception as e:
        raise ProfileError(f"Model execution failed: {e}")

    try:
        events = json.loads(Path(prof_path).read_text())
        node_durs, node_meta, session_init_ms = _parse_events(events)
        if keep_profile:
            try:
                shutil.copy2(prof_path, Path.cwd() / Path(prof_path).name)
            except OSError:
                pass
    finally:
        try:
            if prof_path:
                os.remove(prof_path)
        except OSError:
            pass

    sensitive = set(sensitive_ops or DEFAULT_SENSITIVE)
    layers = []
    for name, durs in node_durs.items():
        meta = node_meta.get(name, {})
        op = meta.get("op", "?")
        mean = sum(durs) / len(durs)
        layers.append(LayerProfile(
            name=name.replace("_kernel_time", ""),
            op=op,
            input_shapes=meta.get("input_shapes", ""),
            output_shapes=meta.get("output_shapes", ""),
            dur_us_mean=round(mean, 3),
            provider=meta.get("provider", ""),
            params=meta.get("params", 0),
            sensitive=op in sensitive,
        ))
    total = sum(x.dur_us_mean for x in layers) or 1.0
    for layer in layers:
        layer.percent = round(100.0 * layer.dur_us_mean / total, 2)
    layers.sort(key=lambda x: x.dur_us_mean, reverse=True)

    wall = sum(times) / len(times)
    return ProfileReport(
        model=str(model_path),
        runs=max(1, runs),
        warmup=max(0, warmup),
        threads=max(1, threads),
        wall_ms_mean=round(wall, 3),
        throughput_per_s=round(1000.0 / wall, 2) if wall else 0.0,
        session_init_ms=round(session_init_ms, 3),
        model_size_bytes=Path(model_path).stat().st_size,
        device="CPUExecutionProvider (host emulation)",
        layers=layers,
        input_shapes=input_shapes,
    )
