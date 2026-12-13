"""Accuracy validation: compare floating-point and quantized model outputs."""
from typing import Dict, List, Optional

import numpy as np

from .calibration import input_specs, random_feeds
from .registry import QuantError


def _ort():
    try:
        import onnxruntime as ort
        return ort
    except ImportError:
        raise QuantError("onnxruntime is required for validation: pip install onnxruntime")


def make_inputs(model_path, count: int = 1, seed: int = 0) -> List[Dict[str, np.ndarray]]:
    specs = input_specs(model_path)
    return [random_feeds(specs, seed + i) for i in range(max(1, count))]


def run_model(model_path, feeds: Dict[str, np.ndarray], providers=None, threads: int = 1) -> Dict[str, np.ndarray]:
    ort = _ort()
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), so, providers=providers or ["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    values = sess.run(None, feeds)
    return dict(zip(names, values))


def _cosine(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return None
    return float(np.dot(a, b) / denom)


def _snr(ref: np.ndarray, test: np.ndarray) -> Optional[float]:
    ref = np.asarray(ref, dtype=np.float64)
    noise = np.asarray(test, dtype=np.float64) - ref
    signal = np.sum(ref ** 2)
    power = np.sum(noise ** 2)
    if power == 0:
        return 99.0
    if signal == 0:
        return None
    return float(10.0 * np.log10(signal / power))


def compare_outputs(ref: Dict[str, np.ndarray], test: Dict[str, np.ndarray]) -> Dict:
    if set(ref) != set(test):
        raise QuantError(f"Output names differ: {sorted(ref)} vs {sorted(test)}")
    per_output = {}
    for name in ref:
        a = np.asarray(ref[name])
        b = np.asarray(test[name])
        if a.shape != b.shape:
            raise QuantError(f"Output '{name}' shape differs: {a.shape} vs {b.shape}")
        diff = b.astype(np.float64) - a.astype(np.float64)
        per_output[name] = {
            "max_abs": float(np.max(np.abs(diff))) if diff.size else 0.0,
            "rmse": float(np.sqrt(np.mean(diff ** 2))) if diff.size else 0.0,
            "cosine": _cosine(a, b),
            "snr_db": _snr(a, b),
        }
    cosines = [v["cosine"] for v in per_output.values() if v["cosine"] is not None]
    return {
        "outputs": per_output,
        "min_cosine": min(cosines) if cosines else None,
        "mean_rmse": float(np.mean([v["rmse"] for v in per_output.values()])),
    }


def evaluate_accuracy(reference_model, quantized_model, samples: int = 4, seed: int = 0) -> Dict:
    feeds = make_inputs(reference_model, count=samples, seed=seed)
    ref_runs = [run_model(reference_model, f) for f in feeds]
    test_runs = [run_model(quantized_model, f) for f in feeds]
    results = [compare_outputs(r, t) for r, t in zip(ref_runs, test_runs)]
    cosines = [r["min_cosine"] for r in results if r["min_cosine"] is not None]
    return {
        "samples": len(feeds),
        "runs": results,
        "min_cosine": min(cosines) if cosines else None,
        "mean_rmse": float(np.mean([r["mean_rmse"] for r in results])),
    }
