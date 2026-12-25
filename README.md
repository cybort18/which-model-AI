<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/header-light.svg" />
    <img alt="which-model-ai — Live Roofline LLM estimator for Windows x86_64" src="assets/header-light.svg" width="880" />
  </picture>
</p>

<p align="center">
  <strong>Windows 10/11 <code>x86_64</code></strong> · Test your PC before downloading local AI models.
</p>

<p align="center">
  <a href="https://github.com/cybort18/which-model-AI/actions/workflows/ci.yml"><img alt="CI status" src="https://img.shields.io/github/actions/workflow/status/cybort18/which-model-AI/ci.yml?branch=main&amp;style=flat-square&amp;label=CI" /></a>
  <a href="https://github.com/cybort18/which-model-AI/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/cybort18/which-model-AI?style=flat-square&amp;color=0e7490" /></a>
  <a href="LICENSE"><img alt="Apache-2.0 license" src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square" /></a>
  <a href="#supported-systems"><img alt="Platform Windows 10/11 x86_64" src="https://img.shields.io/badge/platform-Windows%2010%2F11%20x86__64-0078D4?style=flat-square" /></a>
  <a href="https://github.com/cybort18/which-model-AI/releases/latest"><img alt="Binary size ~3.1 MiB" src="https://img.shields.io/badge/binary-~3.1%20MiB-2ea44f?style=flat-square" /></a>
</p>

`which-model-ai` is a small, single-file tool for Windows that tests your real CPU, RAM, and GPU speed so you can see which local AI models (LLMs) will run well on your PC without downloading any large model files first. It covers 70 open-weight models from 0.14B to 671B parameters.

- **Real speed tests, not spec-sheet guesses:** Runs a short live benchmark on your PC to measure memory speed, processing speed, and slowdown under sustained load.
- **Tiny and self-contained:** One `~3.1 MiB` (`~3.2 MB` decimal) file with no installer, no Administrator prompt, and no leftover files when run through PowerShell.
- **Practical answers:** Shows how much memory each model needs, how fast it writes replies, how long prompts take to start, and when a model should be split between GPU and RAM. Technical formulas live in [METHODOLOGY.md](METHODOLOGY.md).

---

## Sample Output

Rendered from verbatim `which-model-ai v0.2.0` ANSI output (`.\target\release\which-model-ai.exe --standard`) on an AMD Ryzen 3 5300U laptop (4C/8T Zen 2, 12 GiB Flex-Mode DDR4-3200, Radeon Vega 6 Unified UMA, Windows 11 `x86_64`, with background apps occupying most RAM):

<p align="center">
  <img alt="which-model-ai v0.2.0 terminal output on AMD Ryzen 3 5300U with Radeon Vega 6 Unified UMA" src="assets/terminal-demo.png" width="880" />
</p>

*Why `LPR-0.5B`?* A 15W integrated laptop GPU hits the `<= 4 s` startup target at `0.5B` dense parameters, while `Qwen2.5-0.5B-Instruct` runs at `61.7 t/s` (`Usable`) and `Llama-3.2-1B-Instruct` still fits in memory at `24.5 t/s` with a slower `14 s` startup on a 1K-token prompt. Freeing background RAM allows larger `3B–4B` models to fit as well.

<details>
<summary>View verbatim plain-text output (<code>--standard --no-color</code>)</summary>

```text
which-model-ai v0.2.0 | LPR v1.0 | Q4_K_M @ 4096 ctx | Standard
------------------------------------------------------------------------
Rating: LPR-0.5B  (AMD Radeon(TM) Graphics - Unified UMA)
Bottleneck: Prompt processing speed (1K prefill). Larger ~1B-2B models still fit in memory and decode at readable speeds (>= 6 t/s), but long prompts take longer to start.

CAPACITY TIERS (Q4_K_M @ 4096 ctx, 1K prompt)
  Tier           Target            Max Params  Memory Cap  Decode Cap  Prefill Cap  Bottleneck     
  -------------------------------------------------------------------------------------------------
  Realtime       >= 30 t/s, <= 2s        0.2B        2.7B        0.5B         0.2B  Prefill Compute
  Interactive *  >= 15 t/s, <= 4s        0.5B        2.7B        1.0B         0.5B  Prefill Compute
  Usable         >= 6 t/s, <= 10s        1.1B        2.7B        2.5B         1.1B  Prefill Compute
  Alt path: AMD Ryzen 3 5300U with Radeon Graphics (CPU RAM) -> Realtime 0.2B | Interactive 0.4B | Usable 0.9B

HARDWARE MEASUREMENTS
  CPU     : [ALT] AMD Ryzen 3 5300U with Radeon Graphics (4P/0E, 8T | L3 4.0 MiB | AVX2+FMA)
  CPU Perf: STREAM 25.13 GB/s (read 23.77 GB/s) | FP32 308.1/291.0 GFLOPS | INT8 482.7 GOPS | tau 0.94
  Memory  : 11.33 GiB OS RAM (1.96 GiB free) | Physical pool 11.81 GiB | Combined usable 2.44 GiB
  GPU [0] : [PRIMARY] AMD Radeon(TM) Graphics (Unified UMA, LegacyNonMatrix) | Ded 0.48 GiB | Budget 5.59 GiB (Usable 2.44 GiB)
  GPU Perf: STREAM 15.44 GB/s (169 MiB x3) | FP32 945.2/775.9 GFLOPS | tau 0.82 | PCIe N/A (UMA)

COMPATIBLE OPEN-WEIGHT MODELS (Q4_K_M @ 4096 ctx, 1K prompt)
  Model                            Arch              Memory    Decode  1K Prompt  Execution  Status     
  ------------------------------------------------------------------------------------------------------
  Qwen2.5-0.5B-Instruct            Dense 0.5B       0.8 GiB  61.7 t/s      5.8 s  CPU        Usable     
  Llama-3.2-1B-Instruct            Dense 1.2B       1.3 GiB  24.5 t/s       14 s  CPU        Slow Prompt
  Qwen2.5-3B-Instruct              Dense 3.1B       2.6 GiB         -          -  -          Too Large  
  Gemma-3-4B-IT                    Dense 3.9B       3.1 GiB         -          -  -          Too Large  
  Qwen2.5-7B-Instruct              Dense 7.6B       5.3 GiB         -          -  -          Too Large  
  Llama-3.1-8B-Instruct            Dense 8.0B       5.8 GiB         -          -  -          Too Large  
  Gemma-3-12B-IT                   Dense 11.8B      8.1 GiB         -          -  -          Too Large  
  Qwen2.5-14B-Instruct             Dense 14.8B     10.0 GiB         -          -  -          Too Large  
  DeepSeek-V2-Lite-Chat            MoE 15.7B/2.4B   9.9 GiB         -          -  -          Too Large  
  Mistral-Small-24B-Instruct-2501  Dense 23.6B     14.9 GiB         -          -  -          Too Large  
  GLM-4.7-Flash-30B-A3B            MoE 29.9B/3.0B  18.2 GiB         -          -  -          Too Large  
  Qwen3-30B-A3B                    MoE 30.5B/3.3B  18.7 GiB         -          -  -          Too Large  
  Qwen2.5-32B-Instruct             Dense 32.8B     20.6 GiB         -          -  -          Too Large  
  Llama-3.3-70B-Instruct           Dense 70.6B     42.7 GiB         -          -  -          Too Large  
  Showing 14 of 70 verified models. Re-run with --explain to show all 70 models and Roofline math.
```

</details>

---

## Quick Start (Windows `x86_64`)

### 1. Ephemeral Zero-Footprint Run (PowerShell)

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

### 2. Direct Binary Download or Build From Source

- **Prebuilt Binary:** Download `which-model-ai-windows-x86_64.exe` and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/cybort18/which-model-AI/releases/latest) (`~3.1 MiB` / `~3.2 MB` decimal single executable, zero external DLLs).
- **Build From Source (Rust stable on `x86_64-pc-windows-msvc`):**
  ```powershell
  git clone https://github.com/cybort18/which-model-AI.git
  cd which-model-AI
  cargo build --release --locked
  .\target\release\which-model-ai.exe --standard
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
- **Hybrid (`-ngl K`):** On discrete GPUs, models larger than local VRAM can split layers between VRAM and CPU RAM. Passing the reported `-ngl <K>` flag in `llama.cpp` avoids Windows WDDM silently spilling GPU buffers over PCIe into Shared GPU Memory, which causes severe latency cliffs.

---

## CLI Reference

Most users can run `which-model-ai` with no flags at all. Here are the most useful options:

| Flag | Description |
|---|---|
| *(no flags)* | Run the standard benchmark and show the default model summary. |
| `--quick` | Faster screening check (~2 s CPU, ~0.8 s GPU). |
| `--explain` | Show all 70 models plus the formulas and numbers behind the rating. |
| `--json` | Print machine-readable JSON output (`schema_version = "1.0"`). |

<details>
<summary>Advanced options (context length, quantization, KV cache, GPU selection)</summary>

| Flag | Default | Description |
|---|---|---|
| `--context <TOKENS>` | `4096` | Target context window in tokens (`256..=1048576`). |
| `--prompt <TOKENS>` | `min(context, 1024)` | Prompt length used for startup time (`1..=context`; non-default deviates from LPR v1.0 baseline). |
| `--quant <FORMAT>` | `Q4_K_M` | Weight quantization (`F16`, `Q8_0`, `Q6_K`, `Q4_K_M`, `Q3_K_M`, case-insensitive). |
| `--kv-quant <FORMAT>` | `F16` | KV cache precision (`F16`, `Q8_0`, `Q4_0`, case-insensitive; matches `llama.cpp` `-ctk`/`-ctv`; `Q8_0` cuts the KV cache portion by ~46.9%). |
| `--standard` | default | Standard sustained benchmark (~6 s CPU, ~2.5 s GPU; same as omitting mode flags). |
| `--soak` | off | Extended thermal soak benchmark (~45 s CPU, ~15 s GPU). Cannot be combined with `--quick` or `--standard`. |
| `--device <TARGET>` | `auto` | Execution target: `auto`, `cpu`, or 0-based GPU index. |
| `--no-color` | off | Disable ANSI colors (also honors the `NO_COLOR` environment variable and non-TTY pipes). |
| `-h`, `--help` | - | Print usage and exit (`0`). |
| `-V`, `--version` | - | Print version and exit (`0`). |

</details>

---

## Security & Zero-Footprint Transparency

- **100% Userspace:** Runs without Administrator privileges, UAC prompts, kernel drivers, or registry modifications.
- **Zero External DLLs:** GPU micro-benchmarks use DirectX 12 with Windows' inbox FXC shader compiler (`d3dcompiler_47.dll`) and strictly keep every GPU submission chunk under 50 ms (40x below Windows WDDM's 2-second TDR reset timeout).
- **Cryptographic Verification:** `scripts/run.ps1` downloads `SHA256SUMS.txt` alongside the release binary, prints both expected and computed SHA-256 digests, and refuses execution on any mismatch.
- **Build Provenance Attestations:** Every tagged release binary is attested by GitHub Actions. Verify independently with the GitHub CLI:
  ```powershell
  gh attestation verify which-model-ai-windows-x86_64.exe `
    --repo cybort18/which-model-AI `
    --signer-workflow cybort18/which-model-AI/.github/workflows/release.yml
  ```
- **Windows PE Metadata:** Release executables embed standard Windows `VERSIONINFO` metadata via `build.rs` (no UPX packing). Binaries are currently unsigned; see [SECURITY.md](SECURITY.md) for Defender false-positive transparency and vulnerability reporting.
- **Guaranteed Cleanup:** Temporary staging files are deleted inside a `try/finally` retry block on normal exit, error, or `Ctrl+C`.
- **Open Source:** Licensed under [Apache-2.0](LICENSE).

---

## Supported Systems

- **Operating system:** Windows 10 or Windows 11 (64-bit `x86_64`).
- **Graphics card:** Works with NVIDIA, AMD, and Intel GPUs (dedicated or built-in). If no compatible GPU is found, it still runs using your CPU and RAM.
- **Extra software:** None required. No Python, no CUDA Toolkit, no Administrator prompt, and no AI model downloads.
- **Other platforms:** Linux and macOS are not supported yet.

---

## Documentation & Tooling

- [METHODOLOGY.md](METHODOLOGY.md): Formal LPR v1.0 equations, verified GGUF bitrates, empirical calibration tables, and bibliography.
- [docs/research_models_and_math.md](docs/research_models_and_math.md): Primary-source derivation of Roofline equations, GGUF effective bitrates, model registry configs, and `llama-bench` calibration.
- [docs/research_windows_hw.md](docs/research_windows_hw.md): Windows Win32/DXGI/D3D12/WDDM/UMA hardware telemetry and `wgpu` DX12 FXC research notes.
- [SECURITY.md](SECURITY.md): Vulnerability reporting, `irm | iex` verification, build provenance attestations, and unsigned binary disclosure.
- [CONTRIBUTING.md](CONTRIBUTING.md): Development setup, CI checks, model registry guidelines, and calibration data submission.
- [CHANGELOG.md](CHANGELOG.md): Release history and notable changes.
- [tools/calibrate/README.md](tools/calibrate/README.md): Calibration harness for validating `which-model-ai --json` predictions against `llama-bench -o json`.
- [`scripts/sync_models.py`](scripts/sync_models.py): Stdlib-only Hugging Face metadata validator/sync tool for `data/models.json`.
- [LICENSE](LICENSE): Apache License 2.0.
