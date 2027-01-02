# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2027-01-02

### Added
- Linux `x86_64` support via `src/platform/linux/` (`/proc` + `sysfs` CPU/RAM/L3/hybrid topology, cgroup v1/v2 memory and CPU quota clamping, and `ash`/`wgpu` Vulkan GPU probing with dynamic `libvulkan.so.1` loading and graceful CPU-only fallback) alongside shared `src/platform/x86_cpuid.rs`.
- Default `gpu` Cargo feature (`--no-default-features` builds CPU-only binaries without `wgpu`, `pollster`, `bytemuck`, or `ash`), unified cross-platform `src/main.rs`, and POSIX ephemeral runner `scripts/run.sh` with automatic `gnu` (Vulkan) vs. static `musl` (CPU-only) selection, SHA-256 verification, and trap cleanup.
- 3-target `.github/workflows/release.yml` publishing `which-model-ai-windows-x86_64.exe`, `which-model-ai-linux-x86_64` (glibc `>= 2.35`, no hard `DT_NEEDED libvulkan`), and `which-model-ai-linux-x86_64-musl` (`static-pie` / statically linked CPU-only) with a unified `SHA256SUMS.txt`, per-binary build provenance attestations, and automatic release notes extracted from `CHANGELOG.md`.
- Dual-OS `.github/workflows/ci.yml` covering Linux `x86_64` (`gnu` + `musl` `--no-default-features`, `run.sh` syntax/local-binary checks) and Windows `x86_64` (including `--no-default-features` check).
- Updated `README.md`, `CONTRIBUTING.md`, `METHODOLOGY.md`, `SECURITY.md`, `tools/calibrate/README.md`, issue/PR templates, `assets/header-dark.svg`, `assets/header-light.svg`, and `assets/social-preview.png` for Windows + Linux `x86_64` (DX12 & Vulkan).

### Fixed
- Fixed Vulkan GPU memory telemetry in `src/platform/linux/vulkan.rs` so `IntegratedGpu` keeps all `DEVICE_LOCAL` heaps (avoiding BIOS carve-out collapse) and counts `HOST_VISIBLE` fallback bytes when no separate host heap exists; tightened `VirtualGpu`/`Other` discrete classification to `> 2 GiB`.
- Fixed nested cgroup v2/v1 headroom tracking (independent ancestor `min_limit` and `min_avail`), partial `sysfs` sibling-topology fallback, and `cpu_lowpower` hybrid core detection in `src/platform/linux/cpu_ram.rs`, with unit tests covering all three paths.
- Fixed fallback adapter matching in `src/bench/gpu_wgpu.rs` to guard against cross-matching explicit `vk:<ord>:` IDs, and subtracted `local_current_usage_bytes` on `UnifiedUma` `local_budget_bytes == 0` fallback in `src/platform/mod.rs`.
- Hardened `scripts/run.sh` with TLS 1.2+ pinning (`curl --proto '=https' --tlsv1.2`, `wget --https-only --secure-protocol=TLSv1_2`), updated `scripts/run.ps1` to download directly from `releases/latest/download/` (avoiding GitHub REST API rate limits) and prefer `$LocalLeaf` checksum matches, and tightened least-privilege `permissions:` plus size/linkage/smoke checks in `.github/workflows/release.yml` and `.github/workflows/ci.yml`.
- Deduplicated `parse_luid_id` into `src/platform/mod.rs`, gated `platform::windows::dxgi` behind `#[cfg(feature = "gpu")]`, accepted `static-pie linked` `musl` binaries in CI/release checks, and aligned OS-agnostic wording across source comments and docs (preserving `schema_version = "1.0"` JSON field compatibility).

## [0.2.4] - 2027-01-01

### Fixed
- Fixed Qualcomm DXGI vendor ID mapping (`0x4D4F4351` alongside Vulkan `0x5143`, replacing truncated `0x4D4F`) in `GpuVendor::from_pci_vendor_id`.
- Fixed GPU compute-class inference (`GpuComputeClass::infer`) using ASCII token-boundary matching (`contains_token`): routed non-matrix Turing `T400`/`T600`/`T1000`, `Tesla P/M/K`, non-RTX `Titan X`, Maxwell `920MX`/`930MX`/`940MX`, Polaris `RX 550`–`590` / `RX 550X`–`590X`, `Radeon VII`, and RDNA 1 `RX 5300`/`5500`/`5600`/`5700` to `LegacyNonMatrix`; added `V100`/`GV100`/`A16`/`A2`/`A800`/`H800`/`H20`/`L2`/`L20` to `NvidiaTensor` and `R9700` to `AmdRdnaDiscrete`; added RDNA 3.5 `8040S`/`860M`/`840M` to `ModernUmaIgpu`; and routed Meteor Lake Xe-LPG `Intel(R) Arc(TM) Graphics` (no XMX) to `GenericIntegrated` instead of `IntelXmx`.
- Updated `parse_l3_cache_bytes` in `src/platform/windows/cpu_ram.rs` to inspect `GroupCount` and `GroupMasks[0..safe_group_count]` with canonical sorted deduplication (preventing double-counting single L3 domains spanning >64 threads), and returned `bool` from `pin_current_thread`.
- Propagated `PlatformError` from `calibrate_iters` in `src/bench/cpu_compute.rs` when a worker thread fails to complete instead of dropping panicked handles silently.

### Added
- Exposed backward-compatible `bypasses_l3_per_array: Option<bool>` on `CpuBenchmarkResult` (`--json`, omitted when `None`) with a terminal warning when CPU STREAM array sizing falls below McCalpin's `4 * L3` per-array target.
- Disclosed canonical GQA KV curve dispersion (`40.5 * sqrt(P_B)` KiB/tok FP16; `log-log R^2 = 0.54`, `MAPE = 42.8%`, `0.32x–3.62x` spread across 48 dense `standard_gqa` models, excluding SWA/MLA) on long-context reports (`>= 16384` ctx) and in `--explain`, plus the DX12 FXC SM 5.1 FP32 FMA (`mad`) GPU prefill proxy caveat (`+/-15-25%`).
- Added `rust-version = "1.90"` to `Cargo.toml` (matching `ordered-float 5.5.1` from `cargo metadata --filter-platform x86_64-pc-windows-msvc --locked`).
- Added `cargo fmt --all -- --check`, `cargo clippy --all-targets --locked -- -D warnings`, and an end-to-end release build + `--quick --json` smoke test to `.github/workflows/ci.yml`.

### Changed
- Raised `STREAM_MAX_WORKING_SET_BYTES` from `512 MiB` to `2048 MiB` total (still strictly capped at `<= 25%` of `avail_phys`, leaving small-L3 hosts unchanged) with 4 KiB OS page-aligned per-thread chunking and safe alignment fallback preserving the `16 MiB` floor and hard cap.
- Synced stale `18`-model KV fit, `M_overhead`, `eta_bw_gpu_integrated_legacy`, GPU prefill shader wording, and release profile documentation across `src/engine/roofline.rs`, `src/bench/gpu_wgpu.rs`, `METHODOLOGY.md`, `docs/research_models_and_math.md`, and `docs/research_windows_hw.md` (including measured `opt-level = "z"` vs. `opt-level = 3` A/B results).
- Moved inline unit tests out of `src/output/mod.rs` into `src/output/tests.rs` (matching `src/bench/tests.rs` and `src/engine/tests.rs`) and formatted the Rust codebase with `cargo fmt --all`.

## [0.2.3] - 2026-12-30

### Changed
- Added optional `qk_nope_head_dim` and `v_head_dim` fields to `KvAttentionConfig::Mla`, `KvCacheSpec::Mla`, `scripts/sync_models.py`, and the 3 MLA entries in `data/models.json` so uncompressed `Q*K^T + P*V` attention FLOPs use `(qk_nope + qk_rope + v_head_dim)` while keeping KV cache bytes and legacy MLA JSON fallback unchanged.
- Documented uncompressed MLA attention FLOPs vs. absorbed decode, rounded/non-embedding model-card `active_params_b` vs. exact `moe_routing`, and `estimate_prefill_moe_offload` single-token lower bound vs. saturated 512-token upper bound in `METHODOLOGY.md`.
- Aligned `NO_COLOR=""` handling with `no-color.org` (empty string no longer disables color on a TTY; non-empty values still disable color).
- Added non-default `(KV ...)` suffix to `CAPACITY TIERS` and `COMPATIBLE OPEN-WEIGHT MODELS` section headers, smoothed `format_bytes_compact` rollover at `1023.95 MiB` -> `1.00 GiB`, and added `skip_serializing_if` symmetry on `LprBaseline::slots` (omitted when `1`).

### Fixed
- `LprBaseline::for_workload_with_options(quant, 0, kv_dtype, 0)` now returns `prompt_tokens = 0` and `decode_kv_eval_tokens = 0` cleanly when `context_tokens == 0`.
- Capped UMA GPU bandwidth buffer `uma_safe_single` with `.min(avail_phys / 4)` so severe low-RAM hosts (`< 192 MiB` free) never allocate above `25%` of available RAM for a single buffer.

## [0.2.2] - 2026-12-29

### Added
- `--calibration <PATH>` CLI flag and strict partial/full JSON loader (`CalibrationConfig::from_json_file`, UTF-8 BOM-safe, `deny_unknown_fields`, range validation), plus optional uncalibrated `decode_launch_overhead_ms` (default `0.0`).
- `--write-calibration <PATH>` in `tools/calibrate/calibrate.py` emitting exact `CalibrationConfig` JSON keys matching the active backend, plus placement-mismatch warnings when comparing `-ngl 0` CPU runs against GPU predictions.
- `--all-gpus` CLI flag (mutually exclusive with explicit `--device`) to benchmark every detected hardware GPU and compare all paths side by side.
- Analytical MoE routed-expert offload modeling (`--n-cpu-moe` / `-ncmoe K`) via `MoeRoutingSpec`, `ExecutionPlacement::HybridMoeOffload`, `min_cpu_moe_layers`, `decode_tps_moe_offload`, and `estimate_prefill_moe_offload`, backed by Hugging Face `config.json`-verified `moe_routing` metadata for all 11 MoE models in `data/models.json`.
- Display/output filter flags `--fits`, `--arch <dense|moe>`, and `--family <NAME>` (bypassing the curated table cap in terminal output and filtering `models` in `--json`).
- Weekly `.github/workflows/sync-models.yml` workflow and resilient retry/backoff + exit-code separation (`0` OK, `1` drift/error, `2` CLI error, `3` transient network/HTTP `429`/`5xx`) + `--self-test` in `scripts/sync_models.py` (now wired into `ci.yml`).
- `CODE_OF_CONDUCT.md`.
- `--explain` per-model memory breakdown (`Weights / KV / Ovhd / Memory` with `MiB`/`GiB` independent-rounding note and exact byte sums in `--json`), `TPOT` (`ms/tok`), `llama-cli`/`llama-server` inference flag hints (`-ngl`, `-ncmoe`, `-c`, `-np` when `slots > 1`, `-ctk`/`-ctv` when non-`F16` with Flash Attention note, `-` for `DoesNotFit`), and a `Context Limit` note distinguishing `config.json` `max_context` (`*`) from RULER-verified effective reasoning context length.
- Backward-compatible `recommended_ncmoe: Option<u32>` and `tpot_ms: Option<f64>` fields on `ModelEvaluation` (`#[serde(default, skip_serializing_if = "Option::is_none")]`, preserving `schema_version = "1.0"`).
- `--slots <N>` (`1..=128`, default `1`) scaling KV cache memory across `N` concurrent slots via byte-level multiplication (`slots * M_KV`, preserving `InterleavedSwa` sliding-window layers) while keeping decode, `TPOT`, prefill `TTFT`, and `exceeds_native_context` strictly single-stream; adds `LprBaseline::slots`, `JsonOptions::slots` (omitted when `1`), `_for_slots`/`_with_slots` public helpers, and `-c <ctx*slots> -np <slots>` hints (noting `llama-server` static partitioning vs. `-kvu`/`--kv-unified`).

### Fixed
- Fixed `scripts/sync_models.py --write` writing CRLF line endings on Windows (`write_bytes` now enforces UTF-8 LF without BOM).
- Clarified default curated table footer wording from `larger Too Large model(s) omitted` to `larger summary row(s) omitted` (`8 + 6 = 14` curated anchor rows), with singular-row unit test coverage.
- Removed trailing whitespace padding on the final `llama.cpp Flags` column of the `--explain` breakdown table and suppressed table-only notes when filters match zero models.
- Fixed dual-GPU identical-name `[PRIMARY]` tagging in `src/output/terminal.rs` by adding `PathLprEvaluation::adapter_id` (`Option<String>`, `skip_serializing_if = "Option::is_none"`) and matching by adapter ID with `device_name` fallback for legacy JSON.
- Aligned `LprBaseline::for_workload` (`decode_kv_eval_tokens = prompt_tokens.max(context_tokens / 2)`) with `for_workload_with_options`, improved launch-overhead-floor bottleneck diagnostics, capped `run_compute_bench` non-positive `dt` retries at `8`, returned `None` instead of `0.0` for empty PCIe transfer timing samples, and hardened `tools/calibrate/calibrate.py` `--run-llama-bench` with `encoding="utf-8", errors="replace"` and BOM stripping.

### Changed
- Extracted shared `pub(crate) fn median` into `src/bench/mod.rs`, dropped a redundant `crate::engine::quant::` qualification, resolved all 18 `cargo clippy --all-targets --locked -- -D warnings` lints (including `# Safety` docs on the 4 `unsafe` CPU SIMD kernels), updated stale comments/docs (`METHODOLOGY.md`, `--help` `--standard`, `dxgi.rs`, `cpu_compute.rs`, `README.md` binary size), and upgraded `actions/setup-python` from `v5` to `v7` in `.github/workflows/sync-models.yml` (PR #4).

## [0.2.1] - 2026-12-25

### Changed
- Rendered `Too Large` status badges in dimmed text (`SGR 2`) instead of red (`SGR 31`) in the terminal report (`src/output/terminal.rs`), keeping `Slow` in red so runnable and slow-but-fitting models stand out clearly.
- Capped `Too Large` rows in the default curated summary table to the 2 smallest/nearest entries by required memory (`MAX_CURATED_TOO_LARGE = 2`), adding an omitted-count note to the footer while leaving `select_curated_models`'s public signature, `--explain`, and `--json` (`schema_version = "1.0"`) unchanged with all 70 models.
- Refreshed `assets/terminal-demo.png` and the `README.md` sample output from a live Ryzen 3 5300U run with 5.87 GiB free RAM showing the updated table layout.

### Added
- Unit test `low_memory_curated_summary_caps_and_dims_too_large_while_keeping_slow_red` in `src/output/mod.rs` verifying the 2-row `Too Large` cap, ANSI dim vs red styling, and full 70-model coverage in `--explain` and `--json`.

## [0.2.0] - 2026-12-25

### Added
- Exposed `--kv-quant <F16|Q8_0|Q4_0>` (with `KvCacheDtype::from_str` and `ALL`, dynamic `--explain` KV readout, header `(KV ...)` suffix on non-default values, and backward-compatible `options.kv_quant` JSON field defaulting to `"f16"`) and `--prompt <TOKENS>` (`1..=context`, order-independent validation, `decode_kv_eval_tokens >= prompt_tokens` invariant via `LprBaseline::for_workload_with_options` and `ModelRegistry::evaluate_all_with_options`).
- Expanded embedded model registry (`data/models.json`) from 26 to **70 verified open-weight models** (`0.135B–671.026B`, 59 Dense / 11 MoE, 21 families: `55 standard_gqa`, `12 interleaved_swa`, `3 mla`, `35,071 B < 50 KB`), adding sub-1B edge models (`SmolLM2-135M`, `Gemma-3-270M-IT`, `Qwen2.5-0.5B-Instruct`, `Qwen3-0.6B`, `Sailor2-1B-Chat`, `Gemma-3-1B-IT`), reasoning/RLVR/distill models (`R1-Distill-1.5B/14B`, `QwQ-32B`, `Olmo-3-7B-Think`, `Olmo-3.1-32B-Think`, `MiMo-7B-RL`, `Ministral-3-14B-Reasoning`, `Apriel-1.6-15B-Thinker`, `Seed-Coder-8B-Reasoning`, `ERNIE-4.5-21B-A3B-Thinking`), code/enterprise/open-science models (`Qwen2.5-Coder-7B`, `Devstral-Small-2-24B`, `Granite-4.2-3B/8B`, `SmolLM3-3B`, `OLMo-2-1B`, `OLMoE-1B-7B`, `Apertus-8B`, `InternLM3-8B`, `EXAONE-4.0-1.2B/32B`, `GLM-4-9B/4.7-Flash/4.5-Air`, `Seed-OSS-36B`, `Trinity-Mini`, `AFM-4.5B`, `Hunyuan-A13B`, `Qwen3-235B-A22B`, `DeepSeek-R1`), and SEA/Indonesian regional models (`Sailor2-1B/8B-Chat`, `Sahabat-AI-Llama3-8B-IT`). Vision-encoder and MTP-layer weights were stripped using exact `safetensors` shard headers.
- Adaptive dark/light SVG header (`assets/header-dark.svg`, `assets/header-light.svg`), evergreen `1280x640` GitHub social preview card (`assets/social-preview.png`), and rendered ANSI terminal demo (`assets/terminal-demo.png`).

### Fixed
- Replaced naive `-split '\s+'` argument splitting in `scripts/run.ps1` with a quote-aware Win32-style `Split-CliArguments` parser handling double/single quotes, backslash-escaped quotes, and unterminated quote errors inside the `try/finally` block.

### Changed
- Updated `assets/social-preview.png` footer count from `26 models (1.2B-70.6B)` to `70 models (0.14B-671B)`.
- Updated `scripts/sync_models.py` to derive `interleaved_swa` from `layer_types`, handle `num_layers` fallback, guard `kv_lora_rank: null`, preserve `lm_head`-verified `tied_embeddings` when omitted in `config.json`, and track vision/MTP-stripped `TEXT_ONLY_PARAM_REPOS`.
- Added `Qwen/Qwen2.5-0.5B-Instruct` and `zai-org/GLM-4.7-Flash` to default curated CLI rows (`src/output/terminal.rs`), updated hardcoded 26-model assertions/help text to 70, and lowered the registry `max_context` invariant from `8192` to `4096` to accommodate `OLMo-2-1B`, `OLMoE-1B-7B`, and `Sailor2`.
- Updated `README.md` with plain-language opening bullets, removed the early preview note and technical roadmap in favor of a beginner-friendly `Supported Systems` section, softened `SHA-256` wording, and split the CLI Reference into `Most Used` and collapsible `Advanced Options`.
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

[Unreleased]: https://github.com/cybort18/which-model-AI/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/cybort18/which-model-AI/compare/v0.2.4...v0.3.0
[0.2.4]: https://github.com/cybort18/which-model-AI/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/cybort18/which-model-AI/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/cybort18/which-model-AI/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/cybort18/which-model-AI/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/cybort18/which-model-AI/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/cybort18/which-model-AI/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/cybort18/which-model-AI/releases/tag/v0.1.0
