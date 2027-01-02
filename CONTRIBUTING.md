# Contributing to which-model-ai

Thank you for helping improve `which-model-ai`. This guide covers local development, verification commands, model registry updates, and submitting real hardware calibration data.

## Prerequisites

### Windows (`x86_64`)

- Windows 10 or Windows 11 (`x86_64`).
- Rust stable toolchain targeting `x86_64-pc-windows-msvc` (installed via `rustup`).
- Visual Studio Build Tools with C++ x64/x86 tools and the Windows 10/11 SDK (provides `link.exe` and `rc.exe` used by `build.rs` to embed PE `VERSIONINFO` metadata).
- Python 3 (stdlib only; no pip packages required) for `scripts/sync_models.py` and `tools/calibrate/calibrate.py`.

### Linux (`x86_64`)

- Linux (`x86_64`) with a standard C linker (`cc` / `gcc` or `clang`). No Vulkan SDK is required at build time (`ash` / `wgpu` loads `libvulkan.so.1` dynamically at runtime).
- Rust stable toolchain with `x86_64-unknown-linux-gnu` and (for static CPU-only builds) `x86_64-unknown-linux-musl` (`rustup target add x86_64-unknown-linux-musl`).
- Python 3 (stdlib only) for `scripts/sync_models.py` and `tools/calibrate/calibrate.py`.

## Verification Commands

Before opening a pull request, run the same checks enforced by `.github/workflows/ci.yml` for your platform:

### Windows (`PowerShell`)

```powershell
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings

$env:RUSTFLAGS = '-D warnings'
cargo test --locked

$env:RUSTDOCFLAGS = '-D warnings'
cargo doc --no-deps --locked

python -B -m py_compile scripts/sync_models.py tools/calibrate/calibrate.py
python -B scripts/sync_models.py --self-test
python -B scripts/sync_models.py --check --offline
python -B tools/calibrate/calibrate.py --self-test

$parseErrors = $null
[void][System.Management.Automation.Language.Parser]::ParseFile(
  (Resolve-Path 'scripts/run.ps1').Path,
  [ref]$null,
  [ref]$parseErrors
)
if ($parseErrors -and $parseErrors.Count -gt 0) {
  $parseErrors | ForEach-Object { Write-Error $_.Message }
  exit 1
}
```

### Linux (`sh` / `bash`)

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo clippy --all-targets --no-default-features --locked -- -D warnings

RUSTFLAGS="-D warnings" cargo test --locked
RUSTFLAGS="-D warnings" cargo test --no-default-features --locked

RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --locked
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features --locked

sh -n scripts/run.sh && bash -n scripts/run.sh

python3 -B -m py_compile scripts/sync_models.py tools/calibrate/calibrate.py
python3 -B scripts/sync_models.py --self-test
python3 -B scripts/sync_models.py --check --offline
python3 -B tools/calibrate/calibrate.py --self-test
```

When modifying `src/`, `build.rs`, or `Cargo.toml`, also verify the release builds:
- On Windows, confirm `target\release\which-model-ai.exe` stays under 8 MB and embeds PE `VERSIONINFO` metadata:
  ```powershell
  $env:RUSTFLAGS = '-D warnings'
  cargo build --release --locked
  $exe = Get-Item 'target\release\which-model-ai.exe'
  "{0} bytes" -f $exe.Length
  $exe.VersionInfo | Select-Object ProductName, FileVersion, ProductVersion, OriginalFilename, FileDescription
  ```
- On Linux, verify both the GPU-enabled `gnu` binary and static `musl` CPU-only binary build cleanly, stay under 8 MB, and match expected dynamic linking:
  ```sh
  RUSTFLAGS="-D warnings" cargo build --release --locked --target x86_64-unknown-linux-gnu
  RUSTFLAGS="-D warnings" cargo build --release --locked --no-default-features --target x86_64-unknown-linux-musl
  stat -c '%s %n' target/x86_64-unknown-linux-gnu/release/which-model-ai target/x86_64-unknown-linux-musl/release/which-model-ai
  ldd target/x86_64-unknown-linux-gnu/release/which-model-ai
  file target/x86_64-unknown-linux-musl/release/which-model-ai
  ```

## Engineering Standards

- **Primary-source evidence:** Every formula, quantization bitrate, model architecture field, and efficiency coefficient must cite a verifiable primary source (academic paper, Hugging Face `config.json`, `llama.cpp` source file/issue, or measured `llama-bench` output). Do not guess or invent numbers.
- **OS-agnostic architecture:** Keep `src/platform/mod.rs` (`HardwareProbe`, `CpuBackend`, `GpuBackend`), `src/engine/`, `src/registry/`, and `src/output/` free of OS-specific or graphics-API-specific types (isolating Windows `src/platform/windows/` and Linux `src/platform/linux/` behind those traits) so future backends such as macOS can be added cleanly. Also verify any `#[cfg(feature = "gpu")]` gating compiles cleanly under `--no-default-features`.
- **Minimal binary and dependencies:** Keep the Windows dependency graph lean (a single `windows` crate version aligned with `wgpu-hal`, with Linux-only crates like `ash` and `libc` gated to `target_os = "linux"`). Avoid unnecessary build or runtime dependencies, UPX-packed binaries, or external DLL/shared-library requirements for CPU-only execution.
- **Zero warnings and clean CLI output:** Compiler and rustdoc warnings are denied (`-D warnings`). Keep CLI output and documentation in plain, clear English without emojis or decorative ASCII banners.

## Adding or Updating Models

1. Confirm the model's exact Hugging Face repository ID, `config.json` hyperparameters (`num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, explicit `head_dim` if present, `vocab_size`, `tie_word_embeddings`), and any non-standard attention details (sliding window `ISWA`, `MLA`, or sparse MoE active parameters).
2. For multimodal checkpoints whose `safetensors.total` includes a vision tower (such as Gemma 3), store the text-only LLM parameter count matching text GGUF files.
3. Update `data/models.json` and run (`python3` on Linux):
   ```powershell
   python -B scripts/sync_models.py --check
   cargo test --locked
   ```
   Ensure `data/models.json` stays under 50 KB and all registry unit tests pass.

## Submitting Hardware Calibration Data

Real-world paired benchmarks help calibrate `eta_bw`, `eta_comp_cpu_int8`, and `k_comp_vs_fp32` across discrete GPUs, modern iGPUs, and desktop CPUs.

1. Run `which-model-ai`:
   ```powershell
   # Windows (PowerShell):
   .\target\release\which-model-ai.exe --standard --json > host_which.json
   ```
   ```sh
   # Linux (sh/bash):
   ./target/release/which-model-ai --standard --json > host_which.json
   ```
2. Run `llama-bench -o json` on the same machine with matching context and quantization. For **pure CPU** (`-ngl 0`) runs on GPU-enabled `llama.cpp` builds, always pass `-nopo 1 -dev none` to prevent silent GPU `op_offload` during prompt prefill (`ggml-org/llama.cpp#32368`):
   ```sh
   llama-bench -m model-Q4_K_M.gguf -ngl 0 -nopo 1 -dev none -p 512,1024 -n 128 -o json > host_bench.json
   ```
3. Run the calibration harness (`python3` on Linux; handles PowerShell 5.1 UTF-16LE/BOM JSON output cleanly on Windows):
   ```sh
   python -B tools/calibrate/calibrate.py --which-json host_which.json --llama-bench-json host_bench.json
   ```
4. Submit the results using the **Hardware Calibration Report** issue template.

## Reporting Bugs and Security Issues

- For bugs, model requests, or calibration data, open an issue using the templates under `.github/ISSUE_TEMPLATE/`.
- For security vulnerabilities, do **not** open a public issue. Follow [SECURITY.md](SECURITY.md).

## Licensing

By submitting a contribution to this repository, you agree that it will be licensed under the [Apache License 2.0](LICENSE) (see Section 5, "Submission of Contributions").
