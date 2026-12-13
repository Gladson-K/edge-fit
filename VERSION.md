# Version

## Current: 1.0.0 (2026-12-09)

First public release. Follows [Semantic Versioning](https://semver.org): breaking CLI/profile-schema changes
bump MAJOR, new features MINOR, fixes PATCH. The profile JSON schema and rule codes (`EF###`) are public API.

### Release notes: 1.0.0

**Added**
- `edgefit analyze` with text, JSON and Markdown reports and a 0-100 deployability score.
- Ten deployability rules (EF001-EF010) with concrete fix suggestions.
- Four built-in illustrative target profiles and custom JSON profiles.
- `edgefit compare` for multi-target ranking.
- `edgefit fix-shapes` to pin dynamic input shapes.
- CI gating via `--fail-on` and `--fail-under`.
- `edgefit demo` sample models; 17 automated tests; GitHub Actions CI.

**Known limitations**
- ONNX input only.
- Built-in profiles are illustrative and not vendor-certified.
- Latency is a compute-bound lower bound (ignores memory bandwidth, layout, scheduling).
- MACs counted for Conv, ConvTranspose, Gemm, MatMul only.
- Op support is by op type; attribute- and shape-dependent support is not modeled yet.

### Compatibility
Python 3.9+; onnx ≥ 1.14; numpy ≥ 1.23. Tested on Python 3.12 with onnx 1.23.

## Roadmap

| Version | Theme | Planned |
|---|---|---|
| 1.1 | CI integration | GitHub Action + PR comment, SARIF output, attribute-aware op rules |
| 1.2 | Fix and accuracy | Auto-rewrite for common patterns, quantization sensitivity on calibration data, vendor-verified profile packs |
| 1.3 | Benchmarking | Harness comparing predictions to real toolchain outcomes; memory-bandwidth-aware latency |
| 2.0 | Ecosystem | Shared profile registry, TFLite/PyTorch inputs, team dashboard |
