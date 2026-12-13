# EdgeFit

**Know if your model will run on the edge before you fight the toolchain — then quantize and profile it.**

EdgeFit analyzes an ONNX model against a deployment target (NPU, CPU, MCU, open hardware) and reports
what will break, how to fix it, and roughly how big and fast it will be: in seconds, locally, with no
vendor SDK. It can also quantize the model to int8/int16/int4/FP8, run it on ONNX Runtime, and profile
execution layer by layer.

```
$ edgefit analyze transformer_block.onnx --target npu-int8
Target: npu-int8 (int8)   Score: 60/100   Verdict: BLOCKED
Model: 12.42 Kparams | fp32 0.05 MB -> int8 0.01 MB | 229.38 KMACs | 10 nodes | opset 17

Findings (5):
 [ERROR] EF001 Unsupported op: LayerNormalization
    fix: Decompose into ReduceMean/Sub/Mul/Sqrt/Div, ...
```

## Install

```bash
pip install .                 # core analyzer (Python 3.9+)
pip install ".[quant]"        # quantizer + profiler (onnxruntime)
pip install ".[web]"          # optional local web UI/API (FastAPI)
edgefit --version
```

## Quick start

```bash
edgefit demo ./demo                                   # write sample models
edgefit targets                                       # list built-in targets
edgefit hardware --category openhw                    # list open-hardware profiles
edgefit analyze demo/transformer_block.onnx -t npu-int8
edgefit compare demo/cnn_dynamic.onnx                 # rank across all targets
edgefit fix-shapes demo/cnn_dynamic.onnx fixed.onnx --batch 1
edgefit analyze fixed.onnx -f md -o report.md         # text | json | md
```

## Quantize, run and profile

```bash
# Interactive menu: source -> target -> method -> calibration -> validate -> profile
edgefit wizard

# Non-interactive
edgefit quantize demo/cnn_static.onnx --method w8a8 --calib random -o cnn.w8a8.onnx
edgefit quantize model.onnx --target openhw-riscv-int8 --method w8a8 --calib calib.npz
edgefit run demo/cnn_static.onnx --method w8a8 --target openhw-esp32-int8 --profile-level detailed
edgefit profile cnn.w8a8.onnx --reference demo/cnn_static.onnx --runs 10 -f md -o profile.md
edgefit methods            # methods supported by the installed runtime
edgefit methods --all      # include planned/experimental methods
```

Methods: `fp32`, `fp16`, `w8a8`, `w8a8-op`, `w8a8-dyn`, `w8a16`, `w4a16`, `w4a8`, `w16a16`, `fp8`,
`mixed`, `qdq` (planned: `smoothquant`).

Model sources: local ONNX today; opt-in HTTPS with `--allow-download --sha256 <hex>`.
PyTorch/TFLite import is planned.

## Web UI and API (optional)

```bash
pip install ".[web]"
edgefit serve                       # http://127.0.0.1:8000

# or with Docker (published on loopback only)
docker compose up --build
```

The UI runs analysis, quantization and profiling in the browser. The API is documented at
`/api/docs` and exposes `/api/analyze`, `/api/run`, `/api/jobs/{token}/{name}`,
`/api/targets`, `/api/methods`, `/api/hardware` and `/api/health`.

Security defaults: loopback bind, no outbound network calls from the API, bounded uploads
(`EDGEFIT_WEB_MAX_UPLOAD_MB`, default 512 MiB), neutral output names, ONNX external data disabled,
and temporary artifacts that expire (`EDGEFIT_WEB_JOB_TTL_S`, default 1 h). The server has **no
authentication**; `--allow-public` is required for a non-loopback bind. Docker Compose publishes the
port only on `127.0.0.1`. URL downloads stay CLI-only (`--allow-download`).

## Use in CI

```bash
edgefit analyze model.onnx --target npu-int8 --fail-on error --fail-under 80
edgefit run model.onnx --method w8a8 --fail-on-accuracy 0.99 --fail-on-latency 5
```

Exit codes: `0` ok · `1` gate failed · `2` usage or model error.

## Custom and open-hardware targets

Describe your hardware in JSON and pass `--profile my_target.json`. Profiles can extend a built-in:

```json
{
  "extends": "mcu",
  "name": "my-mcu", "category": "openhw", "hardware": "My RV32 board",
  "precision": "int8", "peak_tops": 0.0002, "max_model_mb": 1,
  "power_budget_uw": 1000, "memory_kb": 512, "verified": false
}
```

Unknown keys and invalid values are rejected with a clear error. See `src/edgefit/profiles/`.

## Rules

EF001 unsupported op · EF002 dynamic shapes · EF003 opset range · EF004 unsupported dtype · EF005 risky I/O dtype ·
EF006 model too large · EF007 tensor rank · EF008 quantization-sensitive ops · EF009 attention pattern · EF010 partial estimate.
Details in [FEATURES.md](FEATURES.md).

## Important limitations

- Built-in and open-hardware profiles are **illustrative**, not certified against any vendor SDK. Encode your real toolchain's limits in a custom profile and confirm with the real compiler.
- Open-hardware profiles are `verified: false`; host profiling is CPU emulation, not target-silicon timing.
- Random calibration proves the pipeline works, not model quality. Use real calibration data for accuracy gates.
- Latency from `analyze` is a **compute-bound lower bound**; profiling latency is a host measurement.
- ONNX input only today; op support is judged by op type (attributes not yet modeled).

## Documentation

- [BUSINESS_ANALYSIS.md](BUSINESS_ANALYSIS.md): problem, market hypotheses, model, GTM, risks
- [QUANTIZATION.md](QUANTIZATION.md): quantization methods, hardware coverage, profiling, testing, roadmap
- [FEATURES.md](FEATURES.md): feature list and status
- [VERSION.md](VERSION.md): release notes and roadmap

## Develop

```bash
pip install -e ".[dev]"
python -m unittest discover -s tests -v
ruff check src tests
```

MIT licensed.
