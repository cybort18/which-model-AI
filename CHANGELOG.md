# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Adaptive dark/light SVG header (`assets/header-dark.svg`, `assets/header-light.svg`), evergreen `1280x640` GitHub social preview card (`assets/social-preview.png`), and rendered ANSI terminal demo (`assets/terminal-demo.png`).

### Changed
- Redesigned `README.md` with adaptive `<picture>` header, Phase 1 platform/early-preview callout, unified `flat-square` badge row (including `shields.io` CI status), research document links (`docs/research_models_and_math.md`, `docs/research_windows_hw.md`), and `v0.1.1` sample output with Flex-Mode and `LPR-0.6B` context.
- Regenerated `assets/social-preview.png` without a hardcoded patch version (`LPR v1.0 · Open Source`) and with higher-contrast repository URL text; aligned `assets/terminal-demo.png` to verbatim 2-space table/row indentation.
- Added Dependabot `ignore` rule for `windows >= 0.63.0` in `.github/dependabot.yml` to preserve a single unified `windows` crate graph matching `wgpu-hal 31.0.1`.
- Upgraded GitHub Actions workflow pins to `actions/checkout@v7`, `actions/attest-build-provenance@v4`, and `actions/upload-artifact@v7` (verified input/permission compatibility; `release.yml` steps execute on next tag push).

## [0.1.1] - 2026-12-20

### Added
- Zero-dependency `build.rs` embedding Windows PE `VERSIONINFO` metadata (`CompanyName`, `FileDescription`, `FileVersion`, `InternalName`, `LegalCopyright`, `OriginalFilename`, `ProductName`, `ProductVersion`, `Comments`) on `windows-msvc` binary targets using Windows SDK `rc.exe`.
- PE `VERSIONINFO` metadata assertion in `.github/workflows/release.yml` so future release binaries cannot ship with empty version headers.
- `SECURITY.md` documenting private vulnerability reporting, `irm | iex` inspect-first guidance, SHA-256 and `gh attestation verify` verification, unsigned binary / Windows Defender false-positive transparency, and runtime security scope.
- `CONTRIBUTING.md` covering development setup, CI verification commands, engineering standards, model registry rules, and pure-CPU `llama-bench` calibration submissions.
- `CHANGELOG.md` tracking project releases and notable changes.
- Structured GitHub issue forms (`.github/ISSUE_TEMPLATE/` for bug reports, hardware calibration reports, model requests, and `config.yml`) and `.github/PULL_REQUEST_TEMPLATE.md`.
- `.github/dependabot.yml` for grouped weekly `cargo` and `github-actions` dependency updates.

### Fixed
- Replaced `LICENSE` with verbatim official Apache License 2.0 text from `apache.org/licenses/LICENSE-2.0.txt` (preserving the Appendix copyright line) so automated license detectors recognize `Apache-2.0` cleanly (`9bef93f`).

### Changed
- Updated `README.md` with `gh attestation verify` verification instructions, PE `VERSIONINFO` disclosure, and links to `SECURITY.md`, `CONTRIBUTING.md`, and `CHANGELOG.md`.

## [0.1.0] - 2026-12-15

### Added
- Initial Windows 10/11 `x86_64` release of `which-model-ai` (single ~3.1 MB userspace binary, zero external DLL dependencies).
- OS-agnostic platform trait layer (`HardwareProbe`, `CpuBackend`, `GpuBackend`) in `src/platform/mod.rs` isolating Windows backends for future Linux/macOS support.
- Win32 CPU/RAM probing (`GlobalMemoryStatusEx`, `GetLogicalProcessorInformationEx`, physical P/E-core topology, unique L3 cache summing, `__cpuid` brand/SIMD detection) and P-core pinned multi-threaded STREAM Triad + runtime-dispatched SIMD (`AVX-512 VNNI -> AVX-512F -> AVX2+FMA -> Scalar`) FP32/INT8 compute micro-benchmarks.
- DXGI 1.4/1.6 GPU enumeration with multi-condition WARP/software adapter filtering, `IDXGIAdapter3::QueryVideoMemoryInfo`, `D3D12_FEATURE_ARCHITECTURE::UMA` detection (anti-double-counting UMA memory accounting), and `wgpu 31.0.1` DX12 FXC (`d3dcompiler_47.dll`, SM 5.1) bandwidth, FP32/Q4-dequant compute (`< 50 ms` adaptive TDR chunking), thermal stability (`tau`), and discrete-only PCIe H2D/D2H benchmarks.
- LPR v1.0 Roofline engine covering empirical file-level GGUF bitrates (`F16`, `Q8_0`, `Q6_K`, `Q4_K_M`, `Q3_K_M`, tied-vocab adjustment), exact `StandardGqa` / `InterleavedSwa` / `Mla` KV caches, canonical GQA curve, Dense/MoE decode, `-ngl` hybrid serial harmonic-mean offload, WDDM shared-memory spill detection, and prefill calibration grounded in pure-CPU `llama-bench` measurements.
- Embedded 26-model verified open-weight registry (`data/models.json`, 1.2B to 70.6B) and stdlib-only `scripts/sync_models.py` validator/sync script.
- `lexopt`-based CLI (`--context`, `--quant`, `--quick`, `--standard`, `--soak`, `--device`, `--explain`, `--json`, `--no-color`, `--help`, `--version`), high-contrast zero-emoji terminal report with `NO_COLOR`/non-TTY support, and `schema_version = "1.0"` JSON output.
- Ephemeral SHA-256 verified PowerShell runner (`scripts/run.ps1`) with `try/finally` retry cleanup.
- Stdlib-only `tools/calibrate/calibrate.py` calibration harness supporting Windows PowerShell 5.1 UTF-16LE/UTF-8 BOM JSON inputs and automatic `-nopo 1 -dev none` guarding for pure-CPU `llama-bench` runs.
- Documentation (`README.md`, `METHODOLOGY.md`, `docs/research_models_and_math.md`, `docs/research_windows_hw.md`) and GitHub Actions CI & Release workflows (`.github/workflows/ci.yml`, `.github/workflows/release.yml`) with `< 8 MB` size check, `SHA256SUMS.txt`, and build provenance attestations.

[Unreleased]: https://github.com/cybort18/which-model-AI/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/cybort18/which-model-AI/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/cybort18/which-model-AI/releases/tag/v0.1.0
