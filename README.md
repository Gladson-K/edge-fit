# EdgeFit

**Know if your model will run on the edge before you fight the toolchain.**

EdgeFit analyzes an ONNX model against a deployment target (NPU, CPU, MCU) and reports what will break,
how to fix it, and roughly how big and fast it will be: in seconds, locally, with no vendor SDK.

```
$ edgefit analyze transformer_block.onnx --target npu-int8
Target: npu-int8 (int8)   Score: 60/100   Verdict: BLOCKED
Model: 12.42 Kparams | fp32 0.05 MB -> int8 0.01 MB | 229.38 KMACs | 10 nodes | opset 17

Findings (5):
 [ERROR] EF001 Unsupported op: LayerNormalization
    at: ln
    fix: Decompose into ReduceMean/Sub/Mul/Sqrt/Div, ...
 [ERROR] EF002 Dynamic input shapes
    fix: Pin shapes: edgefit fix-shapes in.onnx out.onnx --batch 1 ...
 [WARN ] EF008 Quantization-sensitive ops
 ...
```

## Install

```bash
pip install .          # from this directory (Python 3.9+)
edgefit --version
```

## Quick start

```bash
edgefit demo ./demo                                   # write sample models
edgefit targets                                       # list built-in targets
edgefit analyze demo/transformer_block.onnx -t npu-int8
edgefit compare demo/cnn_dynamic.onnx                 # rank across all targets
edgefit fix-shapes demo/cnn_dynamic.onnx fixed.onnx --batch 1
edgefit analyze fixed.onnx -f md -o report.md         # text | json | md
```

## Use in CI

```bash
edgefit analyze model.onnx --target npu-int8 --fail-on error --fail-under 80
```

Exit codes: `0` ok · `1` gate failed · `2` usage or model error.

## Custom targets

Describe your hardware in JSON and pass `--profile my_target.json`:

```json
{
  "name": "my-npu", "precision": "int8", "peak_tops": 10, "utilization": 0.3,
  "max_model_mb": 128, "max_rank": 4, "allow_dynamic_shapes": false,
  "unsupported_dtypes": ["DOUBLE"], "warn_io_dtypes": ["INT64"],
  "fragile_ops": ["Softmax"],
  "supported_ops": ["Conv", "Relu", "Gemm", "MatMul", "Add", "Reshape", "Softmax"]
}
```

Unknown keys and invalid values are rejected with a clear error. See `src/edgefit/profiles/` for full examples.

## Rules

EF001 unsupported op · EF002 dynamic shapes · EF003 opset range · EF004 unsupported dtype · EF005 risky I/O dtype ·
EF006 model too large · EF007 tensor rank · EF008 quantization-sensitive ops · EF009 attention pattern · EF010 partial estimate.
Details in [FEATURES.md](FEATURES.md).

## Important limitations

- Built-in profiles are **illustrative**, not certified against any vendor SDK. Encode your real toolchain's limits in a custom profile and confirm with the real compiler.
- Latency is a **compute-bound lower bound**, not a benchmark.
- ONNX only; op support is judged by op type (attributes not yet modeled).

## Documentation

- [BUSINESS_ANALYSIS.md](BUSINESS_ANALYSIS.md): problem, market hypotheses, model, GTM, risks
- [FEATURES.md](FEATURES.md): feature list and status
- [VERSION.md](VERSION.md): release notes and roadmap

## Develop

```bash
pip install -e .
python -m unittest discover -s tests -v
```

MIT licensed.
