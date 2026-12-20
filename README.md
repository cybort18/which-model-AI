# which-model-ai

`which-model-ai` is a zero-bloat, single-binary CLI that actively benchmarks your actual CPU, RAM, and GPU on Windows to tell you which local LLMs will run well on your machine and why. Instead of guessing from marketing spec sheets, it runs cache-bypassing STREAM memory bandwidth and SIMD/DX12 compute probes and feeds them into a Roofline model covering 26 verified open-weight models (1.2B to 70.6B).

---

## Quick Start (Windows x86_64)

### 1. Ephemeral Zero-Footprint Run (PowerShell)

Downloads the latest verified release binary into a temporary directory, checks its SHA-256 hash against `SHA256SUMS.txt`, runs the benchmark, and deletes all temporary files automatically on exit or `Ctrl+C`:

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

- **Prebuilt Binary:** Download `which-model-ai-windows-x86_64.exe` and `SHA256SUMS.txt` from [GitHub Releases](https://github.com/cybort18/which-model-AI/releases/latest) (~3.1 MB single executable, zero external DLLs).
- **Build From Source (Rust stable on `x86_64-pc-windows-msvc`):**
  ```powershell
  git clone https://github.com/cybort18/which-model-AI.git
  cd which-model-AI
  cargo build --release
  .\target\release\which-model-ai.exe --standard
  ```

---

## Sample Output

Captured verbatim from `.\target\release\which-model-ai.exe --standard --no-color` on an AMD Ryzen 3 5300U laptop (4C/8T Zen 2, 12 GiB Flex-Mode DDR4-3200, Radeon Vega 6 Unified UMA, Windows 11 x86_64):

```text
which-model-ai v0.1.0 | LPR v1.0 | Q4_K_M @ 4096 ctx | Standard
------------------------------------------------------------------------
Rating: LPR-0.3B  (AMD Ryzen 3 5300U with Radeon Graphics - CPU RAM)
Bottleneck: Prompt processing speed (1K prefill). Larger ~1B-5B models still fit in memory and decode at readable speeds (>= 6 t/s), but long prompts take longer to start.

CAPACITY TIERS (Q4_K_M @ 4096 ctx, 1K prompt)
  Tier           Target            Max Params  Memory Cap  Decode Cap  Prefill Cap  Bottleneck     
  -------------------------------------------------------------------------------------------------
  Realtime       >= 30 t/s, <= 2s        0.2B        8.2B        1.0B         0.2B  Prefill Compute
  Interactive *  >= 15 t/s, <= 4s        0.3B        8.2B        2.1B         0.3B  Prefill Compute
  Usable         >= 6 t/s, <= 10s        0.8B        8.2B        5.3B         0.8B  Prefill Compute
  Alt path: AMD Radeon(TM) Graphics (Unified UMA) -> Realtime 0.1B | Interactive 0.2B | Usable 0.6B

HARDWARE MEASUREMENTS
  CPU     : [PRIMARY] AMD Ryzen 3 5300U with Radeon Graphics (4P/0E, 8T | L3 4.0 MiB | AVX2+FMA)
  CPU Perf: STREAM 25.77 GB/s (read 28.61 GB/s) | FP32 243.1/221.8 GFLOPS | INT8 437.0 GOPS | tau 0.91
  Memory  : 11.33 GiB OS RAM (5.64 GiB free) | Physical pool 11.81 GiB | Combined usable 6.12 GiB
  GPU [0] : [ALT] AMD Radeon(TM) Graphics (Unified UMA, LegacyNonMatrix) | Ded 0.48 GiB | Budget 5.59 GiB (Usable 5.59 GiB)
  GPU Perf: STREAM 25.12 GB/s (192 MiB x3) | FP32 439.1/416.5 GFLOPS | tau 0.95 | PCIe N/A (UMA)

COMPATIBLE OPEN-WEIGHT MODELS (Q4_K_M @ 4096 ctx, 1K prompt)
  Model                            Arch              Memory    Decode  1K Prompt  Execution  Status     
  ------------------------------------------------------------------------------------------------------
  Llama-3.2-1B-Instruct            Dense 1.2B       1.3 GiB  25.2 t/s       16 s  CPU        Slow Prompt
  Qwen2.5-3B-Instruct              Dense 3.1B       2.4 GiB  10.6 t/s       41 s  CPU        Slow Prompt
  Gemma-3-4B-IT                    Dense 3.9B       2.9 GiB   8.0 t/s       51 s  CPU        Slow Prompt
  Qwen2.5-7B-Instruct              Dense 7.6B       5.1 GiB   4.3 t/s       99 s  CPU        Slow       
  Llama-3.1-8B-Instruct            Dense 8.0B       5.6 GiB   4.0 t/s      105 s  CPU        Slow       
  Gemma-3-12B-IT                   Dense 11.8B      8.1 GiB         -          -  -          Too Large  
  Qwen2.5-14B-Instruct             Dense 14.8B     10.0 GiB         -          -  -          Too Large  
  DeepSeek-V2-Lite-Chat            MoE 15.7B/2.4B   9.9 GiB         -          -  -          Too Large  
  Mistral-Small-24B-Instruct-2501  Dense 23.6B     14.9 GiB         -          -  -          Too Large  
  Qwen3-30B-A3B                    MoE 30.5B/3.3B  18.7 GiB         -          -  -          Too Large  
  Qwen2.5-32B-Instruct             Dense 32.8B     20.6 GiB         -          -  -          Too Large  
  Llama-3.3-70B-Instruct           Dense 70.6B     42.7 GiB         -          -  -          Too Large  
  Showing 12 of 26 verified models. Re-run with --explain to show all 26 models and Roofline math.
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

| Flag | Default | Description |
|---|---|---|
| `--context <TOKENS>` | `4096` | Target context window in tokens (`256..=1048576`). |
| `--quant <FORMAT>` | `Q4_K_M` | Weight quantization (`F16`, `Q8_0`, `Q6_K`, `Q4_K_M`, `Q3_K_M`, case-insensitive). |
| `--quick` | off | Fast screening benchmark (~2 s sustained CPU, ~0.8 s GPU). |
| `--standard` | default | Standard sustained benchmark (~6 s CPU, ~2.5 s GPU; default when omitted). |
| `--soak` | off | Extended thermal soak benchmark (~45 s CPU, ~15 s GPU). Mutually exclusive with `--quick`/`--standard`. |
| `--device <TARGET>` | `auto` | Execution target: `auto`, `cpu`, or 0-based GPU index. |
| `--explain` | off | Show all 26 verified models, Roofline formulas, active coefficients, and 3-axis breakdown. |
| `--json` | off | Emit stable `schema_version = "1.0"` JSON report to stdout. |
| `--no-color` | off | Disable ANSI colors (also honors the `NO_COLOR` environment variable and non-TTY pipes). |
| `-h`, `--help` | - | Print usage and exit (`0`). |
| `-V`, `--version` | - | Print version and exit (`0`). |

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

## Platform Roadmap

- **Phase 1 (Current):** Windows 10/11 `x86_64` (`Win32` CPU/RAM/L3 topology, `DXGI 1.4/1.6` + `D3D12` UMA telemetry, `wgpu` DX12 FXC compute micro-benchmarks).
- **Phase 2 (Planned):** Linux (`sysfs`/`/proc` + Vulkan) and macOS (`sysctl` + Metal UMA) backends implemented directly against the existing OS-agnostic `HardwareProbe`, `CpuBackend`, and `GpuBackend` traits in `src/platform/mod.rs`.

---

## Documentation & Tooling

- [METHODOLOGY.md](METHODOLOGY.md): Formal LPR v1.0 equations, verified GGUF bitrates, empirical calibration tables, and bibliography.
- [SECURITY.md](SECURITY.md): Vulnerability reporting, `irm | iex` verification, build provenance attestations, and unsigned binary disclosure.
- [CONTRIBUTING.md](CONTRIBUTING.md): Development setup, CI checks, model registry guidelines, and calibration data submission.
- [CHANGELOG.md](CHANGELOG.md): Release history and notable changes.
- [tools/calibrate/README.md](tools/calibrate/README.md): Calibration harness for validating `which-model-ai --json` predictions against `llama-bench -o json`.
- `scripts/sync_models.py`: Stdlib-only Hugging Face metadata validator/sync tool for `data/models.json`.
- [LICENSE](LICENSE): Apache License 2.0.
