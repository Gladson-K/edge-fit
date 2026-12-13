# Version

## Current: 1.1.0-dev (quantizer 0.3)

Follows [Semantic Versioning](https://semver.org): breaking CLI/profile-schema changes bump MAJOR,
new features MINOR, fixes PATCH. The profile JSON schema and rule codes (`EF###`) are public API.
The quantization subsystem carries its own maturity track (`0.1 → 2.0`) inside EdgeFit 1.x/2.x.

### Release notes: 1.1.0-dev — quantization + profiling

**Added**
- `edgefit quantize` with a runtime capability registry: `fp32`, `fp16`, `w8a8`, `w8a8-op`,
  `w8a8-dyn`, `w8a16`, `w4a16`, `w4a8`, `w16a16`, `fp8`, `mixed`, `qdq` (planned: `smoothquant`).
- `edgefit wizard` interactive menu for source → target → method → calibration → validation → profiling.
- `edgefit profile` with per-layer ONNX Runtime profiling, hotspot ranking, sensitive-op markers,
  accuracy delta vs FP32, and text/JSON/Markdown reports.
- `edgefit run` one-shot quantize + validate + profile pipeline.
- `edgefit methods` and `edgefit hardware` discovery commands.
- `edgefit serve`: local FastAPI web UI + JSON API with browser analysis, quantization, profiling,
  layer hotspots and artifact downloads (`[web]` extra, OpenAPI at `/api/docs`).
- `Dockerfile` + `docker-compose.yml`: non-root, read-only container with tmpfs jobs, cap-drop,
  loopback-only published port, healthcheck.
- Opt-in HTTPS model download with SHA-256 pinning, size cap, and SSRF/private-host rejection.
- Accuracy validation metrics: min cosine, RMSE, per-output max-abs/cosine/SNR.
- CI gates: `--fail-on-accuracy`, `--fail-on-latency`.
- 14 illustrative open-hardware profiles (`openhw-*`): RISC-V, ESP32, STM32, K210, GAP9 (int8/fp16),
  Coral, Ethos-U, LiteX FPGA, open-FPGA int4, NEAT/Sky130, Raspberry Pi, BeagleBone, RISC-V Vector.
- Profile schema v2: `extends`, `category`, `hardware`, `power_budget_uw`, `memory_kb`, `clock_hz`,
  `macs_per_cycle`, `supported_dtypes`, `verified`, `notes`.
- Optional extras: `[quant]`, `[web]`, `[torch]`, `[tf]`, `[dev]`.

**Changed**
- `targets` output includes profile category.
- 70 automated tests; CI adds quant/web and Docker smoke jobs plus secret/deserialisation scans.
- ONNX external-data loading is disabled for analysis and validation, and download redirects are
  re-validated hop by hop.

**Known limitations**
- ONNX input only; PyTorch/TFLite import planned for quantizer 0.4.
- The web server has no authentication. It binds to loopback by default; a non-loopback bind needs
  `--allow-public`, and Docker Compose publishes the port only on `127.0.0.1`.
- FP16 quantized models normally need a GPU/NPU provider; CPU execution may fail and is reported.
- W8A16/W4A16/W16A16/FP8 depend on the ONNX Runtime version and may use `com.microsoft` QDQ ops.
- Profiling is host CPU emulation, not target-silicon timing.
- Open-hardware profiles are illustrative (`verified: false`); no vendor certification.
- Random calibration is not accuracy evidence.

### Compatibility
Python 3.9+ core; quantizer extras require a recent `onnxruntime` (verified with 1.32 on Python 3.12);
the web extra requires `fastapi`, `uvicorn` and `python-multipart`.
Core deps: `onnx ≥ 1.14`, `numpy ≥ 1.23`, `onnxconverter-common` for FP16.

## Roadmap

| Version | Theme | Planned |
|---|---|---|
| 1.1 | Quantize + profile | Quantizer 0.1–0.3, open-hardware profiles, wizard, layer profiling |
| 1.2 | Import + accuracy | PyTorch/safetensors/TFLite import, SmoothQuant, calibration cache |
| 1.3 | Workflow | Multi-method comparison, batch mode, SARIF, benchmark harness |
| 2.0 | Stable | Frozen schema/CLI, security/privacy review, SBOM, vendor-verified packs |
| 3.0 | Ecosystem | Shared profile registry, device/simulator backends, plugin API, dashboard |

### Quantizer maturity track

`0.1` foundation → `0.2` menu + precision variants → `0.3` profiling → `0.4` import + SmoothQuant →
`0.5` workflow → `1.0` stable → `2.0` ecosystem. See [QUANTIZATION.md](QUANTIZATION.md).
