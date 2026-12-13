# EdgeFit Features

Current release: **v1.0.0**. Status key: ✅ shipped · 🔜 planned.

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

> Built-in profiles are **illustrative**, not certified against any vendor SDK. Always confirm with your real toolchain.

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
| F-27 | Quantization sensitivity analysis on calibration data | 🔜 v1.2 |
| F-28 | TFLite / PyTorch export inputs | 🔜 v2.0 |

## Quality

- 17 automated tests (analyzer, rules, profiles, CLI, shape fixing, error paths).
- Python ≥ 3.9; runtime dependencies: `onnx`, `numpy`.
- CI workflow included (`.github/workflows/ci.yml`).
