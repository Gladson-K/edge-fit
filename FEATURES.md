# EdgeFit Features

Current release: **1.1.0-dev (quantizer 0.3)**. Status key: ✅ shipped · 🔜 planned.

## Analysis

| ID | Feature | Status | Notes |
|---|---|---|---|
| F-01 | ONNX model parsing with automatic shape inference | ✅ v1.0.0 | Falls back gracefully if inference fails |
| F-02 | Op inventory and per-op counts | ✅ v1.0.0 | Custom-domain ops reported as `domain::Op` |
| F-03 | Parameter count and size estimate at target precision | ✅ v1.0.0 | fp32 / fp16 / int8 / int4 |
| F-04 | MAC count for Conv, ConvTranspose, Gemm, MatMul | ✅ v1.0.0 | Dynamic dims assumed = 1; unresolved nodes reported |
| F-05 | Compute-bound latency **lower bound** | ✅ v1.0.0 | From profile peak TOPS × utilization; not a benchmark |

## Deployability rules

| Code | Rule | Severity |
|---|---|---|
| EF001 | Unsupported op (incl. control flow, custom domains) with per-op fix hints | error |
| EF002 | Dynamic input shapes | error (strict targets) / warn |
| EF003 | Opset outside target range | warn |
| EF004 | Unsupported data type (e.g. DOUBLE) | error |
| EF005 | Risky I/O data type (e.g. INT64) | warn |
| EF006 | Model too large for target memory budget | error |
| EF007 | Tensor rank above target limit | warn |
| EF008 | Quantization-sensitive ops at int8/int4 | warn |
| EF009 | Attention/transformer pattern detected | info |
| EF010 | Compute estimate partial (unresolved shapes) | info |

Scoring: start at 100; −12 per error, −4 per warning. Verdict: `blocked` (any error), `ready` (score ≥ 80), otherwise `needs-work`.

## Targets and profiles

| ID | Feature | Status |
|---|---|---|
| F-10 | Built-in illustrative profiles: `npu-int8`, `npu-fp16`, `cpu-int8`, `mcu` | ✅ v1.0.0 |
| F-11 | Custom profiles from JSON (`--profile`) with strict validation | ✅ v1.0.0 |
| F-12 | Multi-target comparison (`compare`) | ✅ v1.0.0 |
| F-13 | Vendor-verified profile packs | 🔜 v1.2 |
| F-14 | Shared profile registry | 🔜 v2.0 |
| F-15 | 14 open-hardware profiles (`openhw-*`) with power/memory/clock metadata | ✅ 1.1 |
| F-16 | Profile schema v2: `extends`, `category`, `verified`, `power_budget_uw` | ✅ 1.1 |
| F-17 | `edgefit hardware [--category openhw] [--json]` | ✅ 1.1 |

> Built-in profiles are **illustrative**, not certified against any vendor SDK. Open-hardware profiles are `verified: false`.

## Quantization (quantizer 0.1–0.3)

| ID | Feature | Status | Notes |
|---|---|---|---|
| Q-01 | Local model source with SHA-256, size cap, format detection | ✅ 0.1 | ONNX native |
| Q-02 | Opt-in HTTPS download with hash pinning and SSRF guard | ✅ 0.1 | `--allow-download`, `--sha256` |
| Q-03 | Method registry with runtime capability probing | ✅ 0.1 | `edgefit methods` |
| Q-04 | FP32 passthrough, FP16 conversion | ✅ 0.1 | FP16 execution needs GPU/NPU |
| Q-05 | W8A8 static QDQ + QOperator, W8A8 dynamic | ✅ 0.1 | default `w8a8` |
| Q-06 | W8A16, W4A16, W4A8, W16A16, FP8 | ✅ 0.2 | experimental; requires recent ORT |
| Q-07 | Mixed precision excluding fragile ops | ✅ 0.2 | profile-driven exclusions |
| Q-08 | Calibration from random / `.npz` / directory | ✅ 0.2 | random is not accuracy evidence |
| Q-09 | Accuracy validation vs FP32 (cosine, RMSE, SNR) | ✅ 0.1 | `--fail-on-accuracy` |
| Q-10 | Interactive wizard menu | ✅ 0.2 | `edgefit wizard` |
| Q-11 | Quantize + validate + profile pipeline | ✅ 0.3 | `edgefit run` |
| Q-12 | SmoothQuant W8A8 | 🔜 0.4 | transformer activation smoothing |
| Q-13 | PyTorch / safetensors / TFLite import | 🔜 0.4 | optional extras |

## Execution profiling (quantizer 0.3)

| ID | Feature | Status | Notes |
|---|---|---|---|
| P-01 | ONNX Runtime per-layer profiling | ✅ 0.3 | CPUExecutionProvider, 1 thread |
| P-02 | Mean/p50-style layer latency, % of node time, params, provider | ✅ 0.3 | sorted hotspots |
| P-03 | Input/output shapes per layer | ✅ 0.3 | from ORT profile args |
| P-04 | Accuracy delta vs FP32 | ✅ 0.3 | `--reference` |
| P-05 | Text / JSON / Markdown profile reports | ✅ 0.3 | `.profile.md`, `.profile.json` |
| P-06 | CI gates: accuracy + host latency | ✅ 0.3 | `--fail-on-accuracy`, `--fail-on-latency` |
| P-07 | Target-silicon profiling via vendor SDKs | 🔜 2.0 | host emulation today |

## Tooling and workflow

| ID | Feature | Status |
|---|---|---|
| F-20 | `analyze` with text / JSON / Markdown output, `-o` file output | ✅ v1.0.0 |
| F-21 | CI gating: `--fail-on {warn,error}` and `--fail-under SCORE` | ✅ v1.0.0 |
| F-22 | `fix-shapes`: pin dynamic inputs (`--batch`, `--shape name=dims`) and re-infer shapes | ✅ v1.0.0 |
| F-23 | `targets` listing and `demo` sample-model generator | ✅ v1.0.0 |
| F-24 | Clear exit codes: 0 ok, 1 gate failed, 2 usage/model error | ✅ v1.0.0 |
| F-25 | Official GitHub Action with PR comments | 🔜 v1.1 |
| F-26 | Auto-rewrite fixes (e.g. decompose LayerNorm, GELU approximation) | 🔜 v1.2 |
| F-27 | Quantization sensitivity analysis on calibration data | ✅ 1.1 |
| F-28 | TFLite / PyTorch export inputs | 🔜 2.0 |
| F-29 | `quantize`, `profile`, `run`, `methods`, `hardware`, `wizard` subcommands | ✅ 1.1 |
| F-30 | `serve`: local web UI + JSON API (`[web]` extra) | ✅ 1.1 |

## Web UI and API (1.1)

| ID | Feature | Status | Notes |
|---|---|---|---|
| W-01 | Browser analysis with findings, score and Markdown download | ✅ 1.1 | Vanilla JS, no CDN |
| W-02 | Browser quantize + validate + profile with layer table and artifact links | ✅ 1.1 | Same pipeline as CLI |
| W-03 | `POST /api/analyze`, `POST /api/run`, `GET /api/jobs/{token}/{name}` | ✅ 1.1 | OpenAPI at `/api/docs` |
| W-04 | Discovery endpoints for targets, methods and open-hardware profiles | ✅ 1.1 | Capability-filtered methods |
| W-05 | Bounded uploads, neutral names, external-data disabled, TTL cleanup | ✅ 1.1 | No API egress |
| W-06 | Docker image + Compose (non-root, read-only, tmpfs, cap-drop) | ✅ 1.1 | Port published on loopback |
| W-07 | Authentication / multi-user isolation | 🔜 2.0 | Server is loopback-only today |

## Quality

- 70 automated tests (analysis, rules, profiles, CLI, shape fixing, sources/egress, quantization,
  validation, profiling, wizard, hardware schema, web API and artifact downloads).
- Python ≥ 3.9; core deps `onnx`, `numpy`; optional `[quant]` adds `onnxruntime`, `onnxconverter-common`;
  optional `[web]` adds `fastapi`, `uvicorn`, `python-multipart`.
- CI workflow included (`.github/workflows/ci.yml`): core matrix, quant/web job, Docker build/smoke,
  secret scan and unsafe-deserialisation scan.
