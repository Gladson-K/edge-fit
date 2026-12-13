# EdgeFit Quantization & Profiling

**Status:** quantizer component **0.3** shipped in `edgefit 1.1.0.dev0`. Core analysis remains 1.0.
The quantizer evolves on its own `0.1 → 2.0` track (see [Roadmap](#roadmap)).

This document covers the quantization and execution-profiling subsystem: what it does, the use cases,
the method and hardware matrices, the CLI/wizard, the implementation, the tests, and the governance
controls. It is engineering documentation, not legal advice.

> **No certification claim.** Hardware profiles are illustrative unless marked verified. Host profiling
> is CPU emulation, not target-silicon timing. Random calibration is never accuracy evidence.

---

## 1. What it does

```
model path/URL ──► format check ──► pre-flight analysis ──► method menu ──► calibrate ──► quantize
      │                                                                                   │
      └────────────────────────── provenance: SHA-256, size cap, opt-in HTTPS ─────────────┘
                                                                                           ▼
                                              accuracy vs FP32 ◄── run ONNX Runtime ◄── profile per layer
                                                           │
                                                           ▼
                                          text / JSON / Markdown reports + CI gates
```

1. Accept a model from a local path or an explicitly allowed HTTPS URL (any known format; ONNX native today).
2. Reuse the existing `analyze`/`evaluate` pre-flight to flag target problems before quantizing.
3. Let the user pick a quantization method from a capability-filtered menu.
4. Quantize with ONNX Runtime (or an optional backend), validate with `onnx.checker`.
5. Run the quantized model and profile per-layer execution.
6. Compare against the FP32 baseline and report accuracy deltas.
7. Emit text/JSON/Markdown reports and enforce CI gates (`--fail-on-accuracy`, `--fail-on-latency`).

## 2. Use cases

| Persona | Scenario | Command | Success metric |
|---|---|---|---|
| Embedded engineer | Fit a CNN on a RISC-V MCU | `edgefit run cnn.onnx --target openhw-riscv-int8 --method w8a8` | fits memory, cosine ≥ threshold |
| TinyML maker | ESP32 / STM32 deployment | `edgefit quantize m.onnx --method w8a8-dyn --target openhw-esp32-int8` | size and op coverage |
| NPU engineer | Transformer on an int8 NPU | `edgefit run tf.onnx --target npu-int8 --method mixed` | fragile ops kept float |
| Edge AI engineer | 4-bit weights for memory | `edgefit quantize llm.onnx --method w4a16 --calib random` | model size reduction |
| CI engineer | Nightly quantization regression | `edgefit run m.onnx --fail-on-accuracy 0.99 --fail-on-latency 5` | exit 1 on regression |
| Researcher / student | Compare recipes across open hardware | `edgefit hardware --category openhw` + `edgefit compare` | ranked size/latency/accuracy |
| HW evaluator | NEAT/Sky130 constraint check | `edgefit analyze d.onnx --target openhw-neat-sky130` | op/memory/power envelope |

## 3. CLI and interactive wizard

```bash
# Interactive menu
edgefit wizard

# Non-interactive quantization
edgefit quantize model.onnx --target openhw-riscv-int8 --method w8a8 --calib calib.npz -o model.w8a8.onnx
edgefit quantize https://host/model.onnx --allow-download --sha256 <hex> --method w8a16

# Quantize + validate + profile in one step
edgefit run model.onnx --target coral --method w8a8 --profile-level detailed --output-dir out

# Profile an existing model, compare to FP32
edgefit profile model.w8a8.onnx --reference model.onnx --runs 10 -f md -o profile.md

# Capability + hardware discovery
edgefit methods            # only methods supported by the installed runtime
edgefit methods --all      # include planned/experimental methods
edgefit hardware --category openhw
edgefit hardware --category openhw --json

# Optional browser UI + JSON API (requires the [web] extra)
edgefit serve
```

Exit codes: `0` ok · `1` CI gate failed · `2` usage/model/dependency error.

### Wizard flow

1. Model path or HTTPS URL (download needs explicit yes + optional SHA-256).
2. Deployment target (all built-in profiles, grouped by category).
3. Quantization method (filtered to what the runtime supports).
4. Calibration: random synthetic (clearly labelled) or a `.npz`/directory.
5. Accuracy validation vs FP32 (yes/no).
6. Profiling (yes/no, run count).
7. Output directory → run → reports written next to the quantized model:
   `*.onnx`, `*.quant.md`, `*.profile.md`, `*.profile.json`.

## 4. Quantization method matrix

Availability is probed at runtime; the menu hides unsupported methods and explains why.

| ID | Weights / Acts | Calibration | Status | Notes |
|---|---|---|---|---|
| `fp32` | fp32 / fp32 | none | stable | baseline, validate + copy |
| `fp16` | fp16 / fp16 | none | stable | CPU support varies by provider/model; GPU/NPU is the reliable target |
| `w8a8` | int8 / int8 | required | stable | default; QDQ, per-channel |
| `w8a8-op` | int8 / int8 | required | stable | QOperator format for legacy runtimes |
| `w8a8-dyn` | int8 / dynamic | none | stable | no calibration data |
| `w8a16` | int8 / int16 | required | experimental | 16-bit activations; opset ≥ 21 / com.microsoft |
| `w4a16` | int4 / int16 | required | experimental | aggressive size reduction |
| `w4a8` | int4 / int8 | required | experimental | weight-only int4 |
| `w16a16` | int16 / int16 | required | experimental | higher-precision fixed point |
| `fp8` | FP8 E4M3 / FP8 E4M3 | required | experimental | Distribution calibration |
| `mixed` | int8 / int8 | required | stable | excludes fragile ops (Softmax, LayerNorm, …) |
| `smoothquant` | int8 / int8 | required | planned (0.4) | transformer activation smoothing |
| `qdq` | as-is | none | stable | validate an already-quantized QDQ model |

Runtime capability: verified locally with `onnxruntime 1.32` (`QInt8`, `QUInt8`, `QInt16`, `QUInt16`,
`QInt4`, `QUInt4`, `QFLOAT8E4M3FN`). Other ORT versions may differ; the registry feature-flags each method.

## 5. Hardware coverage

Built-in illustrative profiles (all `verified: false`):

| Category | Profile | Hardware class | Precision | Memory | Power |
|---|---|---|---|---|---|
| MCU | `mcu` | generic TinyML MCU | int8 | 2 MB | — |
| CPU | `cpu-int8` | general CPU | int8 | 4 GB | — |
| NPU | `npu-int8`, `npu-fp16` | mobile/automotive NPU | int8 / fp16 | 256 MB / 1 GB | — |
| openhw | `openhw-riscv-int8` | RV32/RV64 MCU | int8 | 512 KB | 1 mW |
| openhw | `openhw-esp32-int8` | ESP32-S3 | int8 | 8 MB | 0.5 W |
| openhw | `openhw-stm32-int8` | STM32H7 Cortex-M7 | int8 | 1 MB | 0.3 W |
| openhw | `openhw-k210-int8` | Kendryte K210 KPU | int8 | 6 MB | 0.3 W |
| openhw | `openhw-gap9-int8` | GreenWaves GAP9 NE16 | int8 | 1.5 MB | 1 mW |
| openhw | `openhw-gap9-fp16` | GreenWaves GAP9 vector | fp16 | 1.5 MB | 2 mW |
| openhw | `openhw-coral-int8` | Coral Edge TPU | int8 | 64 MB | 2 W |
| openhw | `openhw-ethos-u-int8` | Arm Ethos-U55/U65 | int8 | 1 MB | 1 mW |
| openhw | `openhw-litex-fpga-int8` | LiteX/VexRiscv FPGA | int8 | 16 MB | 0.5 W |
| openhw | `openhw-fpga-int4` | open FPGA int4 | int4 | 32 MB | 0.75 W |
| openhw | `openhw-neat-sky130` | NEAT / Sky130 envelope | int8 | 16 KB | 10 µW |
| openhw | `openhw-rpi-cpu-int8` | Raspberry Pi 4/5 | int8 | 4 GB | 5 W |
| openhw | `openhw-beaglebone-int8` | BeagleBone AI-64 | int8 | 4 GB | 5 W |
| openhw | `openhw-riscv-vector-int8` | RISC-V RVV SoC | int8 | 4 GB | 1 W |

New profiles use `"extends": "<builtin>"` to inherit op/dtype limits and override hardware metadata.
Schema v2 adds optional fields: `category`, `hardware`, `power_budget_uw`, `memory_kb`, `clock_hz`,
`macs_per_cycle`, `supported_dtypes`, `verified`, `notes`.

> `openhw-neat-sky130` is a **constraint estimate**. EdgeFit does not generate Verilog; the NEAT flow is authoritative.

## 6. Execution profiling

Command: `edgefit profile MODEL [--reference FP32_MODEL] [--runs N] [--threads 1]`.

Reported per layer:

`layer | op | input shapes | output shapes | mean latency (µs) | % of node time | params | provider | sensitive`

Reported in the summary:

- mean wall latency, throughput, session-initialisation time, model size
- accuracy vs FP32: min cosine, mean RMSE, per-output max-abs/RMSE/cosine/SNR
- top latency hotspots (sorted) and quantization-sensitive-op markers
- explicit device label: **CPUExecutionProvider (host emulation)**

Implementation: `SessionOptions.enable_profiling=True`, `CPUExecutionProvider`, `intra_op_num_threads=1`
for reproducible runs; the ONNX Runtime profile JSON is parsed defensively (`cat=Node`, `dur` µs,
`args.op_name/parameter_size/input_type_shape/output_type_shape/provider`). Raw profiles are deleted
unless `--keep-profile`.

## 7. Implementation map

| Path | Responsibility |
|---|---|
| `src/edgefit/sources.py` | local path / opt-in HTTPS resolution, SHA-256, size cap, SSRF guard, format detection |
| `src/edgefit/quant/registry.py` | method registry + runtime capability probing |
| `src/edgefit/quant/calibration.py` | random / `.npz` / directory `CalibrationDataReader` |
| `src/edgefit/quant/validate.py` | random inputs, ORT execution, accuracy metrics (cosine, RMSE, SNR) |
| `src/edgefit/quant/backends/` | `fp16`, `ort_static`, `ort_dynamic`, `mixed`, `passthrough` |
| `src/edgefit/profiling.py` | ORT session runner + per-layer profile parser |
| `src/edgefit/report_profile.py` | text/JSON/Markdown profiling and quantization reports |
| `src/edgefit/pipeline.py` | quantize → validate → profile orchestration |
| `src/edgefit/wizard.py` | interactive menu |
| `src/edgefit/web/app.py` | FastAPI backend: bounded uploads, TTL jobs, sanitized payloads |
| `src/edgefit/web/static/` | dependency-free browser UI (HTML/CSS/JS) |
| `Dockerfile`, `docker-compose.yml` | non-root, read-only container; loopback-only publish |
| `src/edgefit/profiles/openhw-*.json` | open-hardware target profiles |
| `tests/test_sources.py` | egress, hashing, SSRF, size limits |
| `tests/test_quant.py` | registry, methods, accuracy, ONNX validation |
| `tests/test_profiling.py` | layer parsing, renderers |
| `tests/test_wizard.py` | scripted frontend flow |
| `tests/test_cli_quant.py` | CLI + CI gates |
| `tests/test_hardware.py` | profile schema, `extends`, open-hardware coverage |
| `tests/test_web.py` | API, upload limits, sanitized payloads, artifact download |

## 8. Testing frontend and backend

**Quantization backend:** unit tests for the registry, calibration readers, metrics, and profile parsing;
integration tests that quantize `cnn_static.onnx` with each supported method, run `onnx.checker`, execute
with ORT, and assert accuracy (W8A8 cosine ≥ 0.99 on the demo CNN). Security tests cover hash mismatch,
size caps, private-host rejection, redirect rejection, HTTP rejection, unsafe-format rejection, and
download cleanup.

**CLI frontend:** scripted wizard transcripts, EOF/empty-input handling, capability-filtered menus, CLI
exit codes, JSON/Markdown output, and CI gates (`--fail-on-accuracy`, `--fail-on-latency`).

**Web frontend + API:** TestClient coverage for health/discovery, analyze, quantize/profile, upload size
limits, neutral filenames, non-ONNX rejection, unknown methods/targets, and artifact download. A Docker
job builds the image and hits `/api/health` under a read-only root filesystem.

**CI:** core job on Python 3.9/3.11/3.12 (analysis only); quant/web job on Python 3.12 with `.[dev]`;
Docker build + smoke; secret scan; forbidden-deserialisation scan; dependency check and SBOM on release.

## 9. Web UI and API

```bash
pip install ".[web]"
edgefit serve                 # loopback by default, http://127.0.0.1:8000
docker compose up --build     # port published on 127.0.0.1 only
```

| Endpoint | Purpose |
|---|---|
| `GET /` | browser UI |
| `GET /api/health` | version, upload cap, job TTL |
| `GET /api/targets`, `/api/methods`, `/api/hardware` | discovery (methods probe the runtime) |
| `POST /api/analyze` | multipart `file` + `target` → scored report + Markdown |
| `POST /api/run` | multipart `file`, `method`, `target`, `calib`, `samples`, `profile_level` → quant + accuracy + profile + artifacts |
| `GET /api/jobs/{token}/{name}` | expiring artifact download |
| `GET /api/docs` | OpenAPI UI |

Controls: uploads are streamed with a hard cap (`EDGEFIT_WEB_MAX_UPLOAD_MB`, default 512 MiB); the
server renames every upload to `model.onnx` and sanitises response paths; ONNX external data is
disabled; calibration is random/none only (real data stays in the CLI); jobs live in
`EDGEFIT_WEB_JOB_DIR` and are removed after `EDGEFIT_WEB_JOB_TTL_S`; concurrency is bounded by
`EDGEFIT_WEB_MAX_CONCURRENT`. The API performs **no outbound network calls**; URL downloads remain a
CLI-only, opt-in feature.

The server is loopback-first and has **no authentication**. `--allow-public` is required to bind any
other interface. The container runs as a non-root user with a read-only root filesystem, `tmpfs` jobs,
`cap_drop: ALL` and `no-new-privileges`, and Compose publishes `127.0.0.1:8000` only.

## 10. Roadmap

| Quantizer | EdgeFit | Theme | Scope | Exit criteria |
|---|---|---|---|---|
| **0.1** | 1.1 | Foundation | native ONNX sources, registry, fp32/fp16/w8a8/w8a8-op/w8a8-dyn, validation | demo CNN quantizes + runs; tests green |
| **0.2** | 1.2 | Menu + precision | wizard, w8a16/w4a16/w4a8/w16a16/fp8, calibration input, mixed precision, openhw profiles | wizard e2e; methods runtime-filtered |
| **0.3** | 1.3 | Profiling | `profile`/`run`, per-layer table, accuracy delta, reports, gates | deterministic layer profiles; CLI gates tested |
| **0.4** | 1.4 | Import + advanced | PyTorch/`safetensors` import, TFLite import, SmoothQuant, calibration cache | optional extras tested in CI |
| **0.5** | 1.5 | Workflow | multi-method/multi-target compare, batch mode, SARIF | documented CI recipe |
| **1.0** | 2.0 | Stable | frozen CLI/profile schema, full docs, security/privacy review, SBOM, benchmark harness | Tier B release gate passed |
| **2.0** | 3.0 | Ecosystem | remote profile registry, device/simulator backends, plugin API, team dashboard | registry + plugin contract reviewed |

Current implementation delivers **0.1–0.3**. `0.4+` items are explicitly marked planned.

## 11. Governance and security

EdgeFit is a new workspace repository and defaults to **Tier B**.

- Egress denied by default. URL input requires `--allow-download`; HTTPS only; private/loopback/reserved
  hosts rejected; hard size cap (default 2 GiB); SHA-256 recorded and optionally pinned.
- No `pickle.load`/`joblib.load`/`weights_only=False`; ONNX is parsed with `load_external_data=False`.
- Redirects are re-validated hop by hop; a public URL cannot pivot to a private address or `http://`.
- Quantized models are validated with `onnx.checker` before execution.
- `torch.load` (when PyTorch import lands) must use `weights_only=True` or safetensors.
- Web API: loopback by default, no auth, bounded uploads, neutral names, sanitized paths, expiring jobs,
  no API egress; Docker runs non-root, read-only, capability-dropped. Do not bind publicly without a
  reverse proxy that adds authentication.
- Reports can contain model paths and node names; treat them as model metadata. The web API strips
  server-side paths. Models stay local unless the user opts into a download.
- Profiles are illustrative unless `verified: true`; no vendor-certification or safety claims.
- SBOM, secret scan, and dependency review are required at release.

## 12. Limitations

- ONNX input is native; PyTorch/TFLite import is planned (0.4).
- FP16 quantized models generally need a GPU/NPU provider; CPU execution may fail (reported, not hidden).
- W8A16/W4A16/W16A16/FP8 require recent ONNX Runtime and may use `com.microsoft` QDQ ops.
- Random calibration proves the pipeline works, not model quality; use real calibration data for gates.
- Host profiling is not target-silicon timing; `openhw-*` numbers are estimates.
- The web UI has no authentication or multi-user isolation; it is a local tool, not a shared service.
- EdgeFit does not generate Verilog/RTL for the NEAT challenge.
