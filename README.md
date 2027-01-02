<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/header-light.svg" />
    <img alt="which-model-ai — Live Roofline LLM estimator for Windows and Linux x86_64" src="assets/header-light.svg" width="880" />
  </picture>
</p>

<p align="center">
  <strong>Windows 10/11 &amp; Linux <code>x86_64</code></strong> · Test your machine before downloading local AI models.
</p>

<p align="center">
  <a href="https://github.com/cybort18/which-model-AI/actions/workflows/ci.yml"><img alt="CI status" src="https://img.shields.io/github/actions/workflow/status/cybort18/which-model-AI/ci.yml?branch=main&amp;style=flat-square&amp;label=CI" /></a>
  <a href="https://github.com/cybort18/which-model-AI/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/cybort18/which-model-AI?style=flat-square&amp;color=0e7490" /></a>
  <a href="LICENSE"><img alt="Apache-2.0 license" src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square" /></a>
  <a href="#supported-systems"><img alt="Platform Windows &amp; Linux x86_64" src="https://img.shields.io/badge/platform-Windows%20%26%20Linux%20x86__64-0078D4?style=flat-square" /></a>
  <a href="https://github.com/cybort18/which-model-AI/releases/latest"><img alt="Single-binary CLI" src="https://img.shields.io/badge/binary-single%20executable-2ea44f?style=flat-square" /></a>
</p>

`which-model-ai` is a small, single-file tool for Windows and Linux (`x86_64`) that tests your real CPU, RAM, and GPU speed so you can see which local AI models (LLMs) will run well on your machine without downloading any large model files first. It covers 70 open-weight models from 0.14B to 671B parameters.

- **Real speed tests, not spec-sheet guesses:** Runs a short live benchmark on your machine to measure memory speed, processing speed, and slowdown under sustained load.
- **Tiny and self-contained:** Single executable with no installer, no elevated privileges, and no leftover files when run through `scripts/run.ps1` (Windows) or `scripts/run.sh` (Linux).
- **Practical answers:** Shows how much memory each model needs, how fast it writes replies, how long prompts take to start, and when a model should be split between GPU and RAM. Technical formulas live in [METHODOLOGY.md](METHODOLOGY.md).

---

## Sample Output

Rendered from verbatim `v0.3.0` output (`.\target\release\which-model-ai.exe --standard --no-color`) with ANSI colors matching `src/output/terminal.rs`, on an AMD Ryzen 3 5300U laptop (4C/8T Zen 2, 11.33 GiB OS RAM with 5.29 GiB free, Radeon Vega 6 Unified UMA, Windows 11 `x86_64`):

<p align="center">
  <img alt="which-model-ai v0.3.0 terminal output on AMD Ryzen 3 5300U and Radeon Vega 6 UMA with 5.29 GiB free RAM" src="assets/terminal-demo.png" width="880" />
</p>

*Why `LPR-0.5B`?* On this run (Radeon Vega 6 Unified UMA primary path at `19.74 GB/s` GPU STREAM, `952.8/827.5 GFLOPS` FP32, `5.59 GiB` usable UMA budget; `5.29 GiB` free OS RAM / `5.78 GiB` combined usable), 1K-token prompt prefill caps the `<= 4 s` `Interactive` tier at `0.5B` parameters (CPU RAM alternate path: `LPR-0.3B` at `25.05 GB/s` STREAM, `419.3 GOPS` INT8). `Qwen2.5-0.5B-Instruct` hits `61.5 t/s` with a `7.5 s` startup (`Usable`); `Llama-3.2-1B-Instruct` (`24.5 t/s`, `19 s`), `Qwen2.5-3B-Instruct` (`10.3 t/s`, `46 s`), and `Gemma-3-4B-IT` (`7.8 t/s`, `58 s`) still decode at readable speeds (`>= 6 t/s`) with slower prompt startup (`Slow Prompt`); `Qwen2.5-7B-Instruct` (`4.2 t/s`, `113 s`) drops below reading speed (`Slow`); and only the two nearest `Too Large` models (`Llama-3.1-8B-Instruct` at `5.8 GiB`, `Gemma-3-12B-IT` at `8.1 GiB`) appear dimmed, with `7` larger summary rows omitted.

<details>
<summary>View verbatim plain-text output (<code>--standard --no-color</code>)</summary>

```text
which-model-ai v0.3.0 | LPR v1.0 | Q4_K_M @ 4096 ctx | Standard
------------------------------------------------------------------------
Rating: LPR-0.5B  (AMD Radeon(TM) Graphics - Unified UMA)
Bottleneck: Prompt processing speed (1K prefill). Larger ~1B-5B models still fit in memory and decode at readable speeds (>= 6 t/s), but long prompts take longer to start.

CAPACITY TIERS (Q4_K_M @ 4096 ctx, 1K prompt)
  Tier           Target            Max Params  Memory Cap  Decode Cap  Prefill Cap  Bottleneck     
  -------------------------------------------------------------------------------------------------
  Realtime       >= 30 t/s, <= 2s        0.2B        7.8B        0.6B         0.2B  Prefill Compute
  Interactive *  >= 15 t/s, <= 4s        0.5B        7.8B        1.2B         0.5B  Prefill Compute
  Usable         >= 6 t/s, <= 10s        1.2B        7.8B        3.3B         1.2B  Prefill Compute
  Alt path: AMD Ryzen 3 5300U with Radeon Graphics (CPU RAM) -> Realtime 0.1B | Interactive 0.3B | Usable 0.7B

HARDWARE MEASUREMENTS
  CPU     : [ALT] AMD Ryzen 3 5300U with Radeon Graphics (4P/0E, 8T | L3 4.0 MiB | AVX2+FMA)
  CPU Perf: STREAM 25.05 GB/s (read 24.42 GB/s) | FP32 355.3/296.8 GFLOPS | INT8 419.3 GOPS | tau 0.84
  Memory  : 11.33 GiB OS RAM (5.29 GiB free) | Physical pool 11.81 GiB | Combined usable 5.78 GiB
  GPU [0] : [PRIMARY] AMD Radeon(TM) Graphics (Unified UMA, LegacyNonMatrix) | Ded 0.48 GiB | Budget 5.59 GiB (Usable 5.59 GiB)
  GPU Perf: STREAM 19.74 GB/s (192 MiB x3) | FP32 952.8/827.5 GFLOPS | tau 0.87 | PCIe N/A (UMA)

COMPATIBLE OPEN-WEIGHT MODELS (Q4_K_M @ 4096 ctx, 1K prompt)
  Model                  Arch          Memory    Decode  1K Prompt  Execution  Status     
  ----------------------------------------------------------------------------------------
  Qwen2.5-0.5B-Instruct  Dense 0.5B   0.8 GiB  61.5 t/s      7.5 s  CPU        Usable     
  Llama-3.2-1B-Instruct  Dense 1.2B   1.3 GiB  24.5 t/s       19 s  CPU        Slow Prompt
  Qwen2.5-3B-Instruct    Dense 3.1B   2.4 GiB  10.3 t/s       46 s  CPU        Slow Prompt
  Gemma-3-4B-IT          Dense 3.9B   2.9 GiB   7.8 t/s       58 s  CPU        Slow Prompt
  Qwen2.5-7B-Instruct    Dense 7.6B   5.1 GiB   4.2 t/s      113 s  CPU        Slow       
  Llama-3.1-8B-Instruct  Dense 8.0B   5.8 GiB         -          -  -          Too Large  
  Gemma-3-12B-IT         Dense 11.8B  8.1 GiB         -          -  -          Too Large  
  Showing 7 of 70 verified models (7 larger summary rows omitted). Re-run with --explain to show all 70 models and Roofline math.
```

</details>

---

## Quick Start

### Windows 10/11 (`x86_64`)

1. **Ephemeral Zero-Footprint Run (PowerShell):**

   Downloads the latest release into a temporary folder, checks that the file has not been modified (`SHA-256`), runs the benchmark, and deletes all temporary files automatically when finished or on `Ctrl+C`:

   ```powershell
   irm https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.ps1 | iex
   ```

   Pass CLI flags when using `irm | iex` via `$env:WHICH_MODEL_AI_ARGS`:

   ```powershell
   $env:WHICH_MODEL_AI_ARGS = "--quick --explain"
   irm https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.ps1 | iex
   ```

   Prefer to inspect scripts before running? Use the two-step workflow:

   ```powershell
   irm https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.ps1 -OutFile run.ps1
   Get-Content .\run.ps1
   .\run.ps1 -Args "--quick --explain"
   ```

2. **Direct Binary Download or Build From Source:**

   - **Prebuilt Binary:** Download `which-model-ai-windows-x86_64.exe` and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/cybort18/which-model-AI/releases/latest) (`~3.1 MiB` / `~3.3 MB` decimal single executable, zero external DLLs).
   - **Build From Source (Rust stable on `x86_64-pc-windows-msvc`):**
     ```powershell
     git clone https://github.com/cybort18/which-model-AI.git
     cd which-model-AI
     cargo build --release --locked
     .\target\release\which-model-ai.exe --standard
     ```

### Linux (`x86_64`)

1. **Ephemeral Zero-Footprint Run (POSIX `sh`):**

   Automatically selects `which-model-ai-linux-x86_64` (Vulkan GPU + CPU; runner requires glibc `>= 2.35`, with `v0.3.0` binary max symbol `GLIBC_2.34`) on GPU desktops/workstations or `which-model-ai-linux-x86_64-musl` (statically linked CPU-only) on headless VPSes, containers, Alpine/musl hosts, or when `--cpu-only` / `--device cpu` is passed, verifies `SHA256SUMS.txt`, executes, and cleans up on exit or signal:

   ```sh
   curl -fsSL https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.sh | sh
   ```

   Pass CLI flags via `sh -s --` or `WHICH_MODEL_AI_ARGS`:

   ```sh
   curl -fsSL https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.sh | sh -s -- --quick --explain
   ```

   Inspect before running or force a specific variant (`WHICH_MODEL_AI_VARIANT=auto|musl|cpu|vulkan`):

   ```sh
   curl -fsSL https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.sh -o run.sh
   less run.sh
   sh run.sh --cpu-only -- --quick --explain
   ```

2. **Direct Binary Download or Build From Source:**

   - **Prebuilt Binaries:** From [GitHub Releases](https://github.com/cybort18/which-model-AI/releases/latest), download `which-model-ai-linux-x86_64` (Vulkan GPU + CPU; CI-guaranteed glibc `>= 2.35`, with `v0.3.0` binary max symbol `GLIBC_2.34`; loads `libvulkan.so.1` via `dlopen` if present, falling back to CPU-only) or `which-model-ai-linux-x86_64-musl` (fully static CPU-only binary with zero runtime shared-library dependencies for any Linux `x86_64` distro, VPS, or container), plus `SHA256SUMS.txt`. Mark the downloaded file executable (`chmod +x which-model-ai-linux-x86_64` or `chmod +x which-model-ai-linux-x86_64-musl`) before running it.
   - **Build From Source (Rust stable on Linux `x86_64`):**
     ```sh
     git clone https://github.com/cybort18/which-model-AI.git
     cd which-model-AI
     # GPU (Vulkan) + CPU build:
     cargo build --release --locked
     ./target/release/which-model-ai --standard

     # Static CPU-only build (musl):
     rustup target add x86_64-unknown-linux-musl
     cargo build --release --locked --no-default-features --target x86_64-unknown-linux-musl
     ```

---

## Understanding Your Results

### LPR (LLM Parameter Rating) & Tiers

Your headline rating (`LPR-X.XB`) is the largest dense model (in billions of parameters, at `Q4_K_M` and `4096` context by default) that satisfies all three **Interactive** requirements simultaneously: fits in memory, generates at `>= 15 tokens/sec`, and processes a 1K-token prompt in `<= 4 seconds`.

- **Realtime (`>= 30 t/s`, `<= 2s` prompt):** Instant feel; ideal for coding assistants and long reasoning chains.
- **Interactive (`>= 15 t/s`, `<= 4s` prompt):** Smooth streaming (~3x human reading speed); headline LPR score.
- **Usable (`>= 6 t/s`, `<= 10s` prompt):** Matches average human silent reading speed (~5.3 t/s).
- **Slow Prompt:** Fits in memory and generates at readable speed (`>= 6 t/s`), but a 1K-token prompt takes longer than 10 seconds to start. Common on thin-and-light laptops without dedicated GPUs; shorter chat turns still feel usable.
- **Slow / Too Large:** Either generates slower than reading speed (`< 6 t/s`) or exceeds available memory.

### Bottlenecks & Hybrid `-ngl` Offload

- **Memory Capacity:** Your VRAM or available RAM is full before bandwidth or compute runs out. Use a smaller model or lower quantization (`--quant Q3_K_M`).
- **Memory Bandwidth:** Token generation is limited by how fast weights stream from VRAM or RAM. Faster memory (dual-channel RAM, discrete GDDR6/GDDR6X) scales decode speed almost linearly.
- **Prefill Compute:** Processing long prompts is limited by compute throughput before generation begins.
- **Hybrid (`-ngl K`):** On discrete GPUs, models larger than local VRAM can split layers between VRAM and CPU RAM. Passing the reported `-ngl <K>` (or `-ncmoe <K>` for supported sparse MoE models) flag in `llama.cpp` avoids Windows WDDM silently spilling GPU buffers over PCIe into Shared GPU Memory (which causes severe latency cliffs) and prevents out-of-memory errors or host-spill stalls on Linux.

---

## CLI Reference

Most users can run `which-model-ai` with no flags at all. Here are the most useful options:

| Flag | Description |
|---|---|
| *(no flags)* | Run the standard benchmark and show the default model summary. |
| `--quick` | Faster screening check (~2 s CPU, ~0.8 s GPU). |
| `--explain` | Show all 70 models, `Weights / KV / Ovhd` memory breakdown, `TPOT` (`ms/tok`), `llama.cpp` flag hints, `max_context` note, and Roofline formulas. |
| `--json` | Print machine-readable JSON output (`schema_version = "1.0"`). |

<details>
<summary>Advanced options (context length, quantization, KV cache, filtering, multi-GPU, calibration)</summary>

| Flag | Default | Description |
|---|---|---|
| `--context <TOKENS>` | `4096` | Target context window in tokens (`256..=1048576`). |
| `--prompt <TOKENS>` | `min(context, 1024)` | Prompt length used for startup time (`1..=context`; non-default deviates from LPR v1.0 baseline). |
| `--quant <FORMAT>` | `Q4_K_M` | Weight quantization (`F16`, `Q8_0`, `Q6_K`, `Q4_K_M`, `Q3_K_M`, case-insensitive). |
| `--kv-quant <FORMAT>` | `F16` | KV cache precision (`F16`, `Q8_0`, `Q4_0`, case-insensitive; matches `llama.cpp` `-ctk`/`-ctv`; `Q8_0` cuts the KV cache portion by ~46.9%). |
| `--slots <N>` | `1` | Reserve KV cache memory for `N` concurrent slots (`1..=128`; keeps Decode, TPOT, and Prompt single-stream). |
| `--standard` | default | Standard sustained benchmark (~6 s CPU, ~2.5 s GPU; same as omitting mode flags). |
| `--soak` | off | Extended thermal soak benchmark (~45 s CPU, ~15 s GPU). Cannot be combined with `--quick` or `--standard`. |
| `--device <TARGET>` | `auto` | Execution target: `auto`, `cpu`, or 0-based GPU index. Cannot be combined with `--all-gpus`. |
| `--all-gpus` | off | Benchmark every detected hardware GPU and compare all paths side by side. |
| `--calibration <PATH>` | off | Load partial or full JSON `CalibrationConfig` overrides (UTF-8 BOM-safe; rejects unknown fields or out-of-range values). |
| `--fits` | off | Hide `Too Large` models and list all matching models that fit in memory. |
| `--arch <TYPE>` | off | Filter models by architecture (`dense` or `moe`, case-insensitive). |
| `--family <NAME>` | off | Filter models by family substring (case-insensitive, e.g., `Qwen`, `Llama`, `DeepSeek`). |
| `--no-color` | off | Disable ANSI colors (also honors the `NO_COLOR` environment variable and non-TTY pipes). |
| `-h`, `--help` | - | Print usage and exit (`0`). |
| `-V`, `--version` | - | Print version and exit (`0`). |

</details>

---

## Security & Zero-Footprint Transparency

- **100% Userspace:** Runs without Administrator/root privileges, UAC prompts, kernel drivers, or registry/system modifications.
- **Self-Contained Backends:** On Windows, GPU micro-benchmarks use DirectX 12 with Windows' inbox FXC shader compiler (`d3dcompiler_47.dll`) and keep every GPU submission chunk under 50 ms (40x below Windows WDDM's 2-second TDR reset timeout). On Linux, `which-model-ai-linux-x86_64` uses Vulkan SPIR-V compute by dynamically loading `libvulkan.so.1` when present and falling back cleanly to CPU-only on headless systems, while `which-model-ai-linux-x86_64-musl` is statically linked with zero runtime shared-library dependencies.
- **Cryptographic Verification:** Both `scripts/run.ps1` and `scripts/run.sh` download `SHA256SUMS.txt` alongside the release binary, print both expected and computed SHA-256 digests, and refuse execution on any mismatch.
- **Build Provenance Attestations:** Every tagged release binary (`which-model-ai-windows-x86_64.exe`, `which-model-ai-linux-x86_64`, `which-model-ai-linux-x86_64-musl`) is attested by GitHub Actions. Verify independently with the GitHub CLI:
  ```sh
  gh attestation verify which-model-ai-linux-x86_64 \
    --repo cybort18/which-model-AI \
    --signer-workflow cybort18/which-model-AI/.github/workflows/release.yml
  ```
- **Windows PE Metadata:** Windows release executables embed standard `VERSIONINFO` metadata via `build.rs` (no UPX packing). Binaries are currently unsigned; see [SECURITY.md](SECURITY.md) for Defender false-positive transparency and vulnerability reporting.
- **Guaranteed Cleanup:** Temporary staging files are deleted inside a `try/finally` retry block in `scripts/run.ps1` and a `trap ... EXIT INT TERM` cleanup handler in `scripts/run.sh`.
- **Open Source:** Licensed under [Apache-2.0](LICENSE).

---

## Supported Systems

- **Operating system:** Windows 10 or Windows 11 (`x86_64`), and Linux (`x86_64`: CI-guaranteed glibc `>= 2.35` for GPU+CPU with `v0.3.0` binary max symbol `GLIBC_2.34`, or static `musl` CPU-only on any Linux distro, VPS, or container; honors `/proc/meminfo`, cgroup v2/v1 memory and CPU quotas, and `sched_getaffinity`).
- **Graphics card:** Works with NVIDIA, AMD, and Intel GPUs (via DirectX 12 on Windows, or Vulkan via `libvulkan.so.1` on Linux). Software/virtual rasterizers (WARP, llvmpipe, lavapipe, SwiftShader) are excluded; if no compatible GPU or Vulkan driver is found, it still runs using your CPU and RAM.
- **Extra software:** None required on Windows or for CPU-only Linux (`which-model-ai-linux-x86_64-musl`). Linux GPU benchmarking uses your existing Mesa/NVIDIA/Intel Vulkan ICD (`libvulkan.so.1`). No Python, no CUDA Toolkit, no elevated privileges, and no AI model downloads.
- **Other platforms:** macOS is not supported yet.

---

## Documentation & Tooling

- [METHODOLOGY.md](METHODOLOGY.md): Formal LPR v1.0 equations, verified GGUF bitrates, empirical calibration tables, and bibliography.
- [docs/research_models_and_math.md](docs/research_models_and_math.md): Primary-source derivation of Roofline equations, GGUF effective bitrates, model registry configs, and `llama-bench` calibration.
- [docs/research_windows_hw.md](docs/research_windows_hw.md): Windows Win32/DXGI/D3D12/WDDM/UMA hardware telemetry and `wgpu` DX12 FXC research notes.
- [SECURITY.md](SECURITY.md): Vulnerability reporting, `irm | iex` verification, build provenance attestations, and unsigned binary disclosure.
- [CONTRIBUTING.md](CONTRIBUTING.md): Development setup, CI checks, model registry guidelines, and calibration data submission.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md): Community participation and reporting expectations.
- [CHANGELOG.md](CHANGELOG.md): Release history and notable changes.
- [tools/calibrate/README.md](tools/calibrate/README.md): Calibration harness for validating `which-model-ai --json` predictions against `llama-bench -o json`.
- [`scripts/sync_models.py`](scripts/sync_models.py): Stdlib-only Hugging Face metadata validator/sync tool for `data/models.json`.
- [LICENSE](LICENSE): Apache License 2.0.
