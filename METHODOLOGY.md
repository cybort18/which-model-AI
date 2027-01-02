# which-model-ai Methodology & LPR v1.0 Specification

`which-model-ai` estimates local Large Language Model (LLM) feasibility, throughput, and Time to First Token (TTFT) directly from **live micro-benchmarks** on the user's machine rather than static GPU/CPU datasheet lookup tables. All equations, quantization bitrates, and empirical efficiency coefficients below match the Rust implementation in `src/engine/` (`quant.rs`, `roofline.rs`, `lpr.rs`) and `data/models.json`.

---

## 1. Live Hardware Micro-Benchmark Probes

Before evaluating any LLM, `which-model-ai` measures real sustained hardware performance on the host:

1. **CPU Sustainable Memory Bandwidth (STREAM Triad):**
   Implements McCalpin (1995) `stream.c` v5.10 Triad (`a[i] = b[i] + q * c[i]`, `24 B/elem` `f64`, non-temporal `vmovntpd` stores + `sfence` on AVX2/AVX-512) pinned one worker per physical P-core (avoiding SMT sibling contention and hybrid E-core barrier stalls per `llama.cpp#32147`). On Linux, physical core topology, hybrid `cpu_core`/`cpu_atom` splits, `sched_getaffinity` masks, cgroup v2/v1 memory/CPU quotas, `/proc/meminfo`, and sysfs L3 cache sizes (with safe `0` fallback when absent) are respected before sizing arrays. Each array targets `>= max(4 * L3, 32 MiB)` aligned to 4 KiB OS page boundaries per thread chunk (minimizing cross-node boundary page sharing on NUMA hosts), capped at `<= min(25% avail_phys, 2048 MiB)` total working set (`>= 16 MiB` floor) so 96-128 MiB 3D V-Cache CPUs satisfy `4 * L3` per array when free RAM permits while small-L3 hosts stay unchanged and the host avoids swapping. If the cap prevents `4 * L3` per array (low free RAM or extreme server L3), `bypasses_l3_per_array: false` is emitted in `--json` and surfaced as a terminal warning. Pass wall time is aggregated across all workers as `max(t_end) - min(t_start)` to eliminate OS barrier wake-skew. A read-only streaming pass is measured alongside Triad as a diagnostic.
2. **CPU SIMD Compute (FP32 FMA & Q4/INT8 Dot-Product + Thermal `tau`):**
   Runtime-dispatched `AVX-512 VNNI -> AVX-512F -> AVX2+FMA -> Scalar` kernels measure:
   - L1-resident packed Q4 (`0..=15`) x INT8 (`-64..=63`) register-tiled dot-product throughput (`int8_gops`, `2 OPs/MAC`, zero `i16` saturation, bit-identical to scalar).
   - Register-tiled FP32 FMA burst peak and steady-state sustained throughput over the mode window (`--quick`: 2 s, `--standard`: 6 s, `--soak`: 45 s), yielding thermal stability ratio `tau = clamp(sustained / burst, 0.25, 1.0)`.
3. **GPU Telemetry & `wgpu` Micro-Benchmarks (Windows DX12 / Linux Vulkan):**
   - **Windows (DXGI / D3D12):** Enumerates hardware adapters via `IDXGIFactory6::EnumAdapterByGpuPreference(HIGH_PERFORMANCE)` (`IDXGIFactory1` fallback), strictly filtering WARP / Microsoft Basic Render Driver adapters even when `DXGI_ADAPTER_FLAG_SOFTWARE` is cleared. Queries live `IDXGIAdapter3::QueryVideoMemoryInfo` (`LOCAL` & `NON_LOCAL` budgets) and `D3D12_FEATURE_DATA_ARCHITECTURE::UMA`, matching DXGI adapters 1-to-1 to `wgpu` DX12 HAL adapters by `AdapterLuid`, and enforcing inbox FXC (`d3dcompiler_47.dll`, Shader Model 5.1 `cs_5_1`) with zero external DLL dependencies.
   - **Linux (Vulkan + `ash` + sysfs):** Enumerates `wgpu` Vulkan adapters (`dlopen("libvulkan.so.1")` at runtime; absent loader, headless systems, and `--no-default-features` CPU-only builds degrade cleanly to CPU-only), strictly filtering software/virtual rasterizers (`DeviceType::Cpu`, `llvmpipe`, `lavapipe`, `swiftshader`, `softpipe`). Inspects `VkPhysicalDeviceMemoryProperties` (`DEVICE_LOCAL` non-host-visible heaps when present to exclude 256 MiB non-ReBAR BAR apertures), `VK_EXT_memory_budget` (where supported), and Linux sysfs (`/sys/bus/pci/devices/<pci_bus_id>/mem_info_vram_*` and `mem_info_gtt_total` for `amdgpu`, including Mesa RADV APUs where `wgpu-hal` strips `VK_EXT_memory_budget`), matching adapters by PCI bus ID (`pci:...`) or Vulkan ordinal (`vk:...`).
   - **VRAM/UMA Bandwidth (`bandwidth.wgsl`):** Coalesced `vec4<f32>` grid-stride STREAM Triad (`3 * buf_bytes`), targeting `192 MiB` per buffer (busting 64-72 MiB desktop GPU L2/Infinity Cache), clamped `<= min(25% LOCAL.Budget, max_storage_buffer_binding_size, 256 MiB)` plus a UMA free-RAM safety cap (`<= avail_phys / 12` per buffer) and `16 MiB` floor.
   - **GPU FP32 Compute (`compute_gemm.wgsl`):** Register-tiled FP32 FMA kernel (lowered to HLSL `mad` on DX12 or SPIR-V on Vulkan, 8 accumulators, seeded from packed Q4 `u32` nibbles outside the timed loop to defeat constant-folding) with adaptive pilot calibration keeping every `queue.submit()` chunk `< 50 ms` (`[10, 45] ms` target, >40x below Windows WDDM's 2-second `TdrDelay`), plus warmup (`P8 -> P0`) and burst-vs-sustained thermal `tau`.
   - **PCIe H2D / D2H Transfer:** Measured via upload/readback staging copies on `Discrete` GPUs and skipped (`N/A`) on `UnifiedUma` GPUs.

---

## 2. Memory Footprint Model (`M_req`)

Total runtime memory required for a model of total parameters `P_total` (decimal billions, matching Hugging Face `safetensors.total`, text-only LLM parameters for multimodal checkpoints like Gemma 3) at quantization `Q`, context window `C`, KV dtype `b_kv`, and execution backend is:

```text
M_req = M_weights(P_total, Q) + N * M_KV(C, b_kv, arch) + M_overhead(backend, P_total)
```

For `--slots <N>` (`1..=128`, default `1`), `which-model-ai` multiplies the **byte-level** KV cache footprint directly (`N * M_KV(C, b_kv, arch)`) rather than passing `N * C` into the KV formula, ensuring `InterleavedSwa` sliding-window layers (`min(C, W)`) are never undercounted. Slot scaling affects memory capacity, layer offload (`-ngl` / `-ncmoe`), and WDDM spill assessment only; it does **not** model multi-user `vLLM` continuous-batching throughput. For `N > 1`, `--explain` emits `-c <u64(C) * u64(N)> -np <N>` for `llama-cli` / `llama-server`, because `llama-server` defaults to static per-slot partitioning when `-np` is explicit (passing `-kvu`/`--kv-unified` shares `-c` as a dynamic pool on `llama-server` only).

### 2.1 Verified File-Level GGUF Bitrates (`src/engine/quant.rs`)

Pure GGML block structs (`ggml/src/ggml-common.h`) underestimate mixed-precision K-quant GGUFs because `llama-quantize` (`src/llama-quant.cpp`, `llama_tensor_get_type_impl`) promotes `output.weight`, tied `token_embd.weight`, and ~50% of `attn_v`/`ffn_down` tensors to `Q6_K`/`Q5_K`/`Q4_K` while keeping 1D norms in `F32`. `which-model-ai` uses empirical file-level effective bitrates verified across Hugging Face GGUF repositories (8B-70B):

| Format | Pure Block `bpw` (`ggml-common.h`) | Effective File `bpw` (`which-model-ai`) | Bytes / Param | Tied Vocab >= 200k Adjustment |
|---|---:|---:|---:|---:|
| `F16` | 16.0000 | **16.01** | 2.00125 B | +0.00 |
| `Q8_0` | 8.5000 | **8.51** | 1.06375 B | +0.00 |
| `Q6_K` | 6.5625 | **6.57** | 0.82125 B | +0.00 |
| `Q4_K_M` | 4.5000 | **4.87** (+8.2%) | 0.60875 B | **+0.08 bpw** (4.95) |
| `Q3_K_M` | 3.4375 | **3.96** (+15.2%) | 0.49500 B | **+0.08 bpw** (4.04) |

```text
M_weights = P_total * 10^9 * (bpw_eff(Q, vocab_size, tied_embeddings) / 8)
```

### 2.2 Exact KV Cache Architectures (`src/engine/roofline.rs`)

Registry evaluations use each model's exact verified `config.json` attention geometry (always reading explicit `head_dim` before falling back to `hidden_size / H_q`):

1. **Standard GQA / MQA / MHA** (Llama 3.x, Qwen2.5, Qwen3, Mistral, Mixtral, Phi-4):
   ```text
   M_KV(C) = 2 * L * H_kv * d_h * b_kv * C
   ```
2. **Interleaved Sliding-Window Attention (`ISWA`, Gemma 2 & Gemma 3, `llama_kv_cache_iswa`):**
   With `L_global` global layers and `L_local = L - L_global` sliding-window layers capped at window `W` (Gemma 3: `L_global = floor(L / 6)`, `W = 1024`; Gemma 2: `L_global = L / 2`, `W = 4096`):
   ```text
   M_KV_ISWA(C) = 2 * H_kv * d_h * b_kv * (L_global * C + L_local * min(C, W))
   ```
3. **Multi-head Latent Attention (`MLA`, DeepSeek-V2-Lite, GLM-4.7-Flash, DeepSeek-R1, arXiv:2405.04434):**
   ```text
   M_KV_MLA(C) = L * (d_kv_lora + d_qk_rope) * b_kv * C
   ```
   When `qk_nope_head_dim` and `v_head_dim` are present in `data/models.json`, attention FLOPs use the uncompressed `Q*K^T + P*V` sum `(d_qk_nope + d_qk_rope + d_v)` (`2 * L * S_eval * H_q * (d_qk_nope + d_qk_rope + d_v)` decode; `L * S^2 * H_q * (d_qk_nope + d_qk_rope + d_v)` causal prefill), noting that absorbed latent decode in `llama.cpp` uses a different form (`kv_lora_rank + qk_rope_head_dim` for K and `kv_lora_rank` for V plus `S`-independent projection cost). Omitting those optional fields falls back to `2 * head_dim`.
4. **Canonical Abstract GQA Curve (for model-agnostic LPR v1.0 solving):**
   Originally fitted across 18 verified dense GQA models (1.2B-72.7B, log-log `R^2 = 0.756`). Evaluated against the expanded 48 dense `standard_gqa` models in `data/models.json` (0.135B-72.706B), `40.5 * sqrt(P_B)` yields log-log `R^2 = 0.545`, MAPE = `42.8%`, and `actual / pred` spread `0.322x-3.624x` (OLS power-law refit `44.70 * P_B^0.4480` gives log-log `R^2 = 0.553` and does not materially reduce error because `num_kv_heads` varies widely across architectures). At `4096` ctx the `p10-p90` spread has modest impact on `P_mem`, whereas at `>= 16K-128K` ctx headline ratings can diverge substantially; per-model evaluations always use exact `config.json` KV geometry:
   ```text
   M_KV_canonical(P_B, C) = 40.5 * sqrt(P_B) * 1024 * (b_kv / 2.0) * C   [bytes]
   ```

Default KV cache element size is FP16 (`b_kv = 2.0` B/elem, matching `llama.cpp` default). `Q8_0` (`1.0625` B) and `Q4_0` (`0.5625` B) are exposed via `--kv-quant <F16|Q8_0|Q4_0>` (since `v0.2.0`).

### 2.3 Runtime Overhead & Anti-Double-Counting Memory Accounting

Aligned with `llama.cpp` `sched_reserve` compute scratchpad (`n_ubatch = 512`) + driver context + `--fit-target` (`1024 MiB`):

| Backend | `M_overhead` Formula (GiB) | Clamped Range |
|---|---|---|
| Discrete GPU (`DiscreteGpu`) | `0.85 + 0.015 * P_total` | `0.90 - 1.60 GiB` |
| Integrated / UMA GPU (`UnifiedUmaGpu`) | `0.65 + 0.012 * P_total` | `0.65 - 1.60 GiB` |
| CPU-Only System RAM (`CpuOnly`) | `0.45 + 0.010 * P_total` | `0.45 - 1.60 GiB` |

**UMA & Linux Anti-Double-Counting Rules:**
On integrated APUs (`UMA = true` on Windows D3D12, or `DeviceType::IntegratedGpu` on Linux Vulkan), system RAM and GPU-visible memory share the same physical DRAM pool:
- **Windows DXGI UMA:** `LOCAL.Budget` already folds the BIOS carve-out (`DedicatedVideoMemory`) and ~50% of OS RAM (`SharedSystemMemory`) together, while `NON_LOCAL.Budget = 0`. `total_physical_pool = ullTotalPhys + DedicatedVideoMemory` (reconstructing installed DRAM without double-counting `SharedSystemMemory` or `LOCAL.Budget`), `combined_usable = min(0.80 * total_physical_pool, ullAvailPhys + DedicatedVideoMemory)`, `gpu_usable_vram = min(LOCAL.Budget - LOCAL.CurrentUsage, combined_usable)`, and `cpu_usable_ram = min(0.85 * ullTotalPhys, ullAvailPhys, combined_usable)`.
- **Linux Vulkan UMA:** Dedicated BIOS carve-out (when reported via sysfs `mem_info_vram_total`) and GTT/host heap pools (`mem_info_gtt_total` or non-`DEVICE_LOCAL` Vulkan heaps) follow the same `total_physical_pool` and `combined_usable` caps using `/proc/meminfo` (and cgroup limits) so shared UMA pools are never double-counted.

On Discrete GPUs, `gpu_usable_vram = local_budget - local_current_usage` strictly excludes `SharedSystemMemory` / `NON_LOCAL.Budget`. On Windows, that non-local pool is tracked as `wddm_shared_spill_pool_bytes` for WDDM spill warnings; on Linux, there is no Windows WDDM shared spill pool (`shared_system_memory_bytes = 0`, `non_local_budget_bytes = 0`).

---

## 3. Roofline Performance Equations

### 3.1 Single-Device Autoregressive Decode (`TPS_decode`)

During single-batch (`B = 1`) generation, every token streams active model weights (`P_active`; equal to `P_total` for Dense models and strictly `< P_total` for sparse MoE models) plus the active KV cache at average fill `S_eval = C / 2`:

```text
M_read(S_eval) = M_weights(P_active, Q) + M_KV(S_eval, b_kv, arch)
FLOPs_dec      = 2 * P_active * 10^9 + 4 * L_eff(S_eval) * H_q * d_h
TPS_decode     = min(BW_eff / M_read(S_eval), C_eff / FLOPs_dec)
TPOT_ms        = 1000.0 / TPS_decode
```
where `BW_eff = eta_bw * BW_meas` and `L_eff(S_eval) = L_global * S_eval + L_local * min(S_eval, W)` for ISWA (or `L * S_eval` otherwise). `TPOT_ms` (time per output token, `ms/tok`) is strictly single-stream (`B = 1`) and emitted as `tpot_ms` in `--json` only for fitting models with finite `TPS_decode > 0.0`.

### 3.2 Hybrid `-ngl` Offload vs. Windows WDDM Shared-Memory Spill

Verified from `llama.cpp` `src/llama-model.cpp` (`i_gpu_start = max(L + 1 - ngl, 0)`):

- **Regime A - Explicit Partial Offload (`-ngl k`, `0 < k < L + 1` fitting inside local VRAM):**
  Offloaded fraction `alpha = k / (L + 1)` executes on GPU; `(1 - alpha)` executes on CPU RAM. Weights never traverse PCIe during decode; only the single-token hidden-state vector crosses once (`T_sync = 0.25 ms`):
  ```text
  T_tok(alpha) = max(alpha * M_read / BW_eff_gpu, alpha * FLOPs_dec / C_eff_gpu)
               + max((1 - alpha) * M_read / BW_eff_cpu, (1 - alpha) * FLOPs_dec / C_eff_cpu)
               + T_sync
  TPS_hybrid   = 1 / T_tok(alpha)
  ```
  Because effective bandwidth is the weighted harmonic mean (Amdahl's Law), offloading 80% of layers to a fast GPU yields ~30% of full GPU speed rather than 80%. On Unified UMA APUs, GPU and CPU share the same DRAM controller, so `which-model-ai` never recommends hybrid layer splitting on UMA.
- **Regime B - Windows WDDM Shared GPU Memory Spill (Unbounded `-ngl` Overflow on Windows):**
  On Windows, when allocations exceed physical local VRAM on a discrete GPU, WDDM silently virtualizes overflow pages (`alpha_spill`) into host RAM over PCIe, forcing fine-grained GPU stalls (`eta_pcie = 0.60`, `T_wddm_fault = 2.0 ms`):
  ```text
  T_tok_spill = (alpha_local * M_read / BW_eff_gpu)
              + (alpha_spill * M_read / (eta_pcie * BW_pcie))
              + T_wddm_fault
  ```
  Whenever a model exceeds local VRAM on a discrete GPU, `which-model-ai` computes `max_safe_gpu_layers`, recommends explicit `-ngl <k>` (or `-ncmoe <k>` for supported MoE models), and on Windows flags the WDDM spill penalty (on Linux, where no WDDM shared spill pool exists, overflowing local VRAM causes out-of-memory errors or host-spill stalls unless explicit layer/expert offloading is passed).

### 3.3 Prompt Prefill & Time to First Token (`TTFT`)

For a prompt of length `S` processed in micro-batches of `n_ubatch = 512` (`n_batches = ceil(S / n_ubatch)`):

```text
FLOPs_prefill   = 2 * P_active * 10^9 * S + FLOPs_causal_attn(S, arch)
M_prefill_read  = n_batches * M_weights(P_active, Q) + M_KV(S, b_kv, arch)
tau_eff         = clamp(clamp(S / n_ubatch, 0.25, 1.0) * thermal_tau, 0.25, 1.0)
T_comp          = FLOPs_prefill / (tau_eff * C_eff)
T_mem           = M_prefill_read / BW_eff
TTFT            = max(T_comp, T_mem)
```

For ISWA local layers with window `W < S`, causal attention FLOPs are strictly bounded by the banded trapezoid `2 * (2 * S * W - W^2) * H_q * d_h` rather than full quadratic `2 * S^2 * H_q * d_h`.

---

## 4. LPR v1.0 (LLM Parameter Rating) Specification

**LPR v1.0** provides a standardized, comparable parameter-count rating (`LPR-X.XB`) for a dense canonical GQA model at `Q4_K_M`, `4096` context, `F16` KV cache, `1024`-token prompt, and `2048`-token average decode KV fill (or at custom `--quant` / `--context` when overridden):

| LPR Tier | Min Decode Speed | Max 1K Prompt TTFT | UX Grounding |
|---|---:|---:|---|
| **Realtime** | `>= 30 tok/s` | `<= 2.0 s` | MLPerf Llama-3.1-8B Interactive (33.3 t/s) / coding & reasoning |
| **Interactive** *(Headline)* | `>= 15 tok/s` | `<= 4.0 s` | ~3x human silent reading speed; responsive chat |
| **Usable** | `>= 6 tok/s` | `<= 10.0 s` | Human silent reading pace (~5.3 t/s, Brysbaert 2019) & MLPerf 70B floor |

For each tier, `which-model-ai` solves three exact closed-form parameter ceilings (exact quadratic roots in `sqrt(P_B)` across all three piecewise overhead segments):

```text
P_max(tier) = min(P_mem, P_bw(tier), P_comp(tier))
```

The tightest ceiling identifies the primary bottleneck (`Memory Capacity`, `Memory Bandwidth`, or `Prefill Compute`), and any secondary ceiling within `10%` (`headroom_ratio <= 1.10`) is reported as a co-bottleneck.

---

## 5. Empirical Calibration Coefficients (`src/engine/roofline.rs`)

All defaults below are calibrated against primary-source `llama-bench` measurements (`ggml-org/llama.cpp` CUDA `#15013`, Vulkan `#10879`, ROCm `#15021`, Metal `#4167`, ARM `#30069`, `laptop-llm-bench`, and pure-CPU x86 PRs `#22525`, `#33343`, `#30991`, `#33664`, `#22250`, `#29397`):

### 5.1 Decode Bandwidth Utilization (`eta_bw` vs. Measured STREAM Triad)

| Backend / Class | `CalibrationConfig` Field | Default | Verified Range |
|---|---|---:|---:|
| Discrete GPU | `eta_bw_gpu_discrete` | **0.85** | 0.80 - 0.90 |
| Modern UMA iGPU (RDNA 3 / Xe2 / Apple) | `eta_bw_gpu_integrated_modern` | **0.78** | 0.72 - 0.82 |
| Default Integrated GPU | `eta_bw_gpu_integrated_default` | **0.75** | 0.68 - 0.78 |
| Legacy Non-Matrix iGPU (Vega / Gen11 / Iris Xe-LP) | `eta_bw_gpu_integrated_legacy` | **0.65** | 0.55 - 0.70 |
| Host CPU SIMD (Physical P-cores) | `eta_bw_cpu_simd` | **0.80** | 0.75 - 0.85 |

### 5.2 Prefill Compute Calibration (`eta_comp` / `k_comp_vs_fp32`)

| Backend / Compute Class | Calibration Basis | Default | Notes |
|---|---|---:|---|
| NVIDIA Tensor (`NvidiaTensor`) | `k_comp_vs_fp32` | **2.20x** | FP16/INT8 Tensor Cores (CUDA / Vk `coopmat2`) exceed FP32 FMA probe |
| Intel Arc / Xe2 XMX (`IntelXmx`) | `k_comp_vs_fp32` | **2.10x** | XMX matrix engines (`KHR_coopmat`) exceed FP32 FMA probe |
| AMD RDNA 3/4 Discrete (`AmdRdnaDiscrete`) | `k_comp_vs_fp32` | **0.85x** | Dual-issue FP32 / WMMA (`#10879`, `#15021`) |
| Modern UMA iGPU (`ModernUmaIgpu`) | `k_comp_vs_fp32` | **0.65x** | RDNA 3 780M / 8060S / Apple Silicon UMA |
| Legacy Non-Matrix (`LegacyNonMatrix`) | `k_comp_vs_fp32` | **0.30x** | AMD Vega / Polaris, Intel Iris Xe-LP / UHD, NVIDIA GTX/Pascal |
| Generic Discrete / Integrated | `k_comp_vs_fp32` | **0.85x / 0.50x** | Conservative fallback for unrecognized hardware |
| **x86-64 CPU (Primary)** | **`eta_comp_cpu_int8`** | **0.40x** | Applied directly to measured L1 `int8_q4_dot` GOPS (`0.33 - 0.45x` verified) |
| **x86-64 CPU (Fallback Only)** | **`k_comp_cpu_vs_fp32`** | **0.85x** | Used ONLY when direct INT8 probe is absent (`0.65 - 1.10x` verified) |

**Primary-Source Pure-CPU Verification Note:**
Pure-CPU prefill calibration is grounded strictly in verified CPU-only `llama-bench` measurements:
- `#22525` (Ryzen 7 5800X AVX2 `ggml_gemm_q4_K_8x8_q8_K`: ~105 GFLOPS/core e2e ~ `0.70x` FP32, `~0.33x` L1 `int8_q4_dot`; i7-11700 / Xeon 6443N AVX-512 `0.58-0.61x` FP32).
- `#33343` (i7-13700 6P Qwen3.5-4B Q4_K_M: AVX2 `93.2 t/s` = `0.78x` FP32; AVX-VNNI `130.6 t/s` = `1.09x` FP32).
- `#30991` (i9-12900K 8P Qwen3.8-27B Q3_K_M: AVX2 `24.81 t/s` = `1.07x` FP32; AVX-VNNI `30.91 t/s` = `1.33x` FP32).
- `#33664` (Xeon Silver 4210R 10C AVX-512 VNNI Qwen3-8B Q4_K_M: `45.7 t/s` = `0.83x` FP32).
- `#22250` (Ryzen 5 9600X 6C Zen 5 Llama-2-7B Q5_0: AVX2 `78.01 t/s` = `1.07x` FP32; AVX-512 VNNI `125.55 t/s` = `0.86x` FP32).
- `#29397` (Ryzen AI MAX+ 395 16C Zen 5 Qwen3-4B Q4_K_M: AVX-512 `380.5 t/s` = `0.66x` FP32; AVX-512 VNNI+VBMI `568.1 t/s` = `0.99x` FP32, `~0.33x` `int8_q4_dot`).

Issue `#34640` (`271.7 t/s pp512` on Ryzen 5 5600X with `-ngl 0`) was explicitly **excluded** from CPU prefill calibration because the reporter used a Windows Vulkan build on a GTX 1660 SUPER host without `-nopo 1` / `-dev none`: per `ggml-org/llama.cpp#32368`, `-ngl 0` keeps `tg128` (`8.67 t/s`) on CPU while `op_offload` (`batch >= 32`) silently offloads `pp512` matrix multiplications to the GPU. `#34640` is retained exclusively for `tg128` CPU decode bandwidth (`8.67 t/s`).

---

## 6. Honest Engineering Disclosures & Limitations

1. **Portable FP32 GPU Compute Probe (DX12 FXC SM 5.1 / Vulkan SPIR-V) vs. Native Matrix Hardware:**
   To stay a self-contained single binary (using inbox `d3dcompiler_47.dll` on Windows or `dlopen("libvulkan.so.1")` on Linux without CUDA/ROCm/oneAPI SDKs), the GPU compute kernel measures portable FP32 FMA rather than vendor-specific CUDA Tensor Core / ROCm WMMA / Intel XMX intrinsics. Real quantized prefill throughput is mapped via architecture-calibrated `k_comp_vs_fp32` factors. While measured FP32 captures actual boost clocks, power limits, and thermal throttling, vendor-specific kernel regressions or novel driver releases can shift real `llama-bench` prefill by +/-15-25%.
2. **Short-Term vs. Long-Term Thermal Stability (`tau`):**
   `--standard` measures sustained stability over 6 s (CPU) and 2.5 s (GPU), capturing immediate turbo power-limit (PL2 -> PL1) drop-off. Thin-and-light laptops with heat-pipe thermal soak periods of 30-90 seconds should run `--soak` (45 s CPU / 15 s GPU) for worst-case sustained `tau`.
3. **Asymmetric Flex-Mode RAM:**
   Laptops populated with asymmetric DIMMs (e.g., 8 GiB + 4 GiB DDR4-3200) run dual-channel (~51.2 GB/s theoretical) in the lower symmetric window and drop to single-channel (~25.6 GB/s) in the upper asymmetric region. Live STREAM measurements reflect whichever physical DRAM region Windows allocates at benchmark time; results can vary between single- and dual-channel bands when system memory is heavily occupied.
4. **MoE Routed-Expert Offload (`--n-cpu-moe` / `-ncmoe K`):**
   For the 11 sparse MoE models in `data/models.json` with Hugging Face `config.json`-verified `moe_routing` metadata (`moe_layers`, `routed_expert_params_b`, `active_routed_params_b`), discrete-GPU overflow evaluation compares both uniform layer splitting (`-ngl K`) and expert-only offloading (`-ncmoe K`, keeping attention, KV cache, dense leading layers, shared experts, embeddings, and `(M - K)` layers' routed experts in VRAM while placing `K` layers' routed experts in RAM) and reports whichever fitting option yields higher decode throughput. Note two known analytical simplifications pending paired discrete-GPU `llama-bench -ncmoe` runs:
   - `moe_routing` matches exact `config.json` shard dimensions, while `active_params_b` preserves rounded/non-embedding model-card figures (so `total - routed` can exceed `active - active_routed` on some entries such as `ERNIE-4.5-21B-A3B-Thinking`, `Trinity-Mini`, `GLM-4.7-Flash`, `GLM-4.5-Air`, and `DeepSeek-R1`).
   - `estimate_prefill_moe_offload` reads `active_routed_params_b` per micro-batch (single-token lower bound); uniform routing over `n_ubatch = 512` touches nearly all `routed_expert_params_b` (saturated upper bound), while real prompts are topic-clustered in between. `-ncmoe K` also uses `1 * hybrid_sync_latency_ms` (`0.25 ms`) as an optimistic analytical floor rather than a calibrated per-layer round-trip constant.
5. **Per-Token Decode Launch Overhead (`decode_launch_overhead_ms`):**
   Single-device decode defaults to `decode_launch_overhead_ms = 0.0` (no uncalibrated universal constant assumed across CUDA, Vulkan, Metal, and CPU backends), so theoretical decode throughput on very small (`< 1B`) or ultra-sparse MoE models on high-bandwidth discrete GPUs represents a bandwidth upper bound. Users and calibration runs can supply an explicit additive floor via `--calibration <PATH>`.
6. **Release Profile (`opt-level = "z"` vs. `opt-level = 3`):**
   An alternating 3-pair `--standard` A/B check on Ryzen 3 5300U (3.29 MB vs. 4.95 MB binary, +50.1%) showed no STREAM bandwidth gain (`25.04` vs. `24.18 GB/s` median Triad) and slightly lower/noisier INT8 Q4-dot (`578.2` vs. `479.8 GOPS` median), while FP32 FMA was `+8.8%` mean higher (`327.0` vs. `300.6 GFLOPS`, consistent with unrolling `FP32_STEPS_PER_OUTER_ITER = 16`). Because INT8 Q4-dot is the primary CPU prefill input and STREAM uses explicit SIMD intrinsics, release builds retain `opt-level = "z"`.

---

## 7. Empirical Calibration Protocol

To validate or refine `eta_bw`, `eta_comp_cpu_int8`, `k_comp_vs_fp32`, and optional `decode_launch_overhead_ms` on real hardware, use the stdlib-only harness in `tools/calibrate/calibrate.py` (documented in `tools/calibrate/README.md`):

1. Capture `which-model-ai --standard --json > host_which.json`.
2. Capture `llama-bench -o json` on the same machine (always passing `-nopo 1 -dev none` for pure CPU `-ngl 0` measurements to prevent silent GPU `op_offload` per `#32368`).
3. Run `python tools/calibrate/calibrate.py --which-json host_which.json --llama-bench-json host_bench.json --write-calibration host_cal.json` to compute decode & prefill MAPE and emit partial `CalibrationConfig` JSON overrides loadable via `which-model-ai --calibration host_cal.json`.

For automated Hugging Face drift checks, `scripts/sync_models.py` uses bounded retries with exponential backoff and distinct exit codes (`0` = matched, `1` = drift or validation error, `2` = CLI usage error, `3` = transient network / HTTP `429`/`5xx` error).

---

## 8. Primary References

1. McCalpin, J. D. (1995). *Memory Bandwidth and Machine Balance in Current High Performance Computers*. IEEE TCCA Newsletter, pp. 19-25. https://www.cs.virginia.edu/stream/ref.html
2. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4), 65-76. https://doi.org/10.1145/1498765.1498785
3. Pope, R., et al. (2023). *Efficiently Scaling Transformer Inference*. MLSys 2023 / arXiv:2211.05102. https://arxiv.org/abs/2211.05102
4. Yuan, Z., et al. (2024). *LLM Inference Unveiled: Survey and Roofline Model Insights*. arXiv:2402.16363. https://arxiv.org/abs/2402.16363
5. MLCommons Inference Working Group. *MLPerf Inference Rules*. https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc
6. Brysbaert, M. (2019). *How many words do we read per minute? A review and meta-analysis of reading rate*. Journal of Memory and Language, 109, 104047. https://doi.org/10.1016/j.jml.2019.104047
7. Jiang, A. Q., et al. (2024). *Mixtral of Experts*. arXiv:2401.04088. https://arxiv.org/abs/2401.04088
8. DeepSeek-AI (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. arXiv:2405.04434. https://arxiv.org/abs/2405.04434
9. Gemma Team, Google DeepMind (2025). *Gemma 3 Technical Report*. arXiv:2503.19786. https://arxiv.org/abs/2503.19786
10. `ggml-org/llama.cpp` source & scoreboards: `ggml/src/ggml-common.h`, `src/llama-quant.cpp`, `src/llama-model.cpp`, `src/llama-context.cpp`, `common/common.h`; Discussions `#15013`, `#10879`, `#15021`, `#4167`, `#30069`; Issues/PRs `#22525`, `#22250`, `#29397`, `#30991`, `#33343`, `#33664`, `#32368`, `#34640`, `#31229`, `#32147`.
