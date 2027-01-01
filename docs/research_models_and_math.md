# Primary-Source Research: Mathematical Performance Model, GGUF Quantization, Open-Weight Model Registry & Empirical `llama-bench` Calibration

**Project:** `which-model-ai` (Windows Zero-Bloat Local LLM Hardware Estimator CLI)  
**Scope:** Strictly primary-source verified academic equations, `llama.cpp` quantization & runtime overhead internals, Hugging Face `config.json` architectural metadata (originally 26 flagship models + 5 variants, expanded in `data/models.json` to **70 verified models, 0.135B-671.026B**), and empirical `llama-bench` efficiency (`η_bw`, `η_comp`) & `-ngl` hybrid offload calibration.
**Verification Date:** December 2026 (live fetches from `arxiv.org`, `cs.virginia.edu`, `github.com/mlcommons/inference_policies`, `github.com/ggml-org/llama.cpp`, and `huggingface.co`).

---

## Executive Summary & Recommended Implementation Constants

Before diving into primary proofs, the table below summarizes the verified constants and key architectural corrections derived from primary sources for direct use in `which-model-ai`:

| Parameter / Formula | Recommended Value | Primary Basis & Critical Correction |
|---|---|---|
| **STREAM Triad Bytes / Iter** | `3 × sizeof(T)` (24 B for `f64`, 12 B for `f32`) | McCalpin `stream.c` v5.10 (`a[j] = b[j] + q * c[j]`). Each array $\ge 4 \times \sum \text{LLC}$ (and $\ge 192\text{–}256\text{ MiB}$ on modern GPUs to bypass 64–72 MB L2/Infinity Cache). |
| **Effective File-Level GGUF `bpw`** | `F16: 16.01`, `Q8_0: 8.51`, `Q6_K: 6.57`, **`Q4_K_M: 4.87`**, **`Q3_K_M: 3.96`** | **Critical discrepancy vs pure block structs:** `ggml-common.h` gives pure `block_q4_K = 4.50 bpw` and `block_q3_K = 3.4375 bpw`, but `llama-quant.cpp` promotes `output.weight`, tied embeddings, and ~50% of `attn_v`/`ffn_down` tensors to `Q6_K`/`Q5_K`/`Q4_K`. Real HF GGUFs average **4.87 bpw** (`Q4_K_M`, +8.2%) and **3.96 bpw** (`Q3_K_M`, +15.2%). |
| **Runtime Memory Reserve (`M_overhead`)** | `dGPU`: `clamp(0.85+0.015*P_B, 0.90, 1.60)` GiB<br>`UMA`: `clamp(0.65+0.012*P_B, 0.65, 1.60)` GiB<br>`CPU`: `clamp(0.45+0.010*P_B, 0.45, 1.60)` GiB | Matches `src/engine/roofline.rs` (`OverheadProfile`) and `llama.cpp` `common/common.h` default `fit_params_target = 1024 MiB` per device (`--fit-target`), covering `sched_reserve` compute graph buffers (~350–770 MiB), CUDA/Vulkan driver context (~200–450 MiB), and GGUF metadata. |
| **Canonical Abstract LPR KV Curve (FP16)** | $\text{KV}_{\text{FP16}}(P_B) \approx 40.5 \cdot \sqrt{P_B}\text{ KiB/tok}$ | Original 18-model fit: log-log $R^2 = 0.756$. Current 48 dense `standard_gqa` models (0.135B–72.706B): log-log **$R^2 = 0.545$**, MAPE = **42.8%**, `actual / pred` spread `0.322x–3.624x` (refit `44.70 * P_B^0.448` gives $R^2 = 0.553$). **Registry models always use exact per-model `(L, H_kv, head_dim, SWA, MLA)`.** |
| **Explicit `head_dim` Rule** | Always read explicit `head_dim` before falling back to `hidden_size / num_attention_heads` | **Critical catch:** Qwen3-4B/32B/30B-A3B, Mistral-Small-24B, Gemma 2 (2B/9B), and Gemma 3 (4B/12B) ALL define explicit `head_dim != hidden_size / H`. Naive derivation causes 25%–100% KV cache errors. |
| **Decode Bandwidth Efficiency (`η_bw`) vs Measured STREAM Triad (`BW_meas`)** | `gpu_discrete`: **0.85** (0.75 vs spec)<br>`gpu_integrated`: **0.75** (modern: **0.78**; legacy Vega/Gen11: **0.65**)<br>`cpu_simd`: **0.80** (0.72 vs spec, physical P-cores) | Derived from primary `llama-bench` measurements (`#15013`, `#10879`, `#15021`, `#4167`, `#34640` `tg128`, `#31229`, `#30069`, `laptop-llm-bench`); matches `CalibrationConfig` defaults in `src/engine/roofline.rs`. |
| **Prefill Compute Factor (`k_comp_vs_fp32` / `η_comp,int8`)** | NVIDIA CUDA/Vk coopmat2: **2.0–2.4×** FP32<br>AMD RDNA3 dGPU: **0.85×** FP32<br>Intel Xe2 XMX iGPU: **2.1×** FP32<br>RDNA3/Apple UMA iGPU: **0.65×** FP32<br>Legacy Vega/non-matrix iGPU: **0.30×** FP32<br>x86-64 CPU (primary): **0.40×** measured L1 `int8_q4_dot` (0.33–0.45×)<br>x86-64 CPU (FP32 fallback): **0.85×** FP32 (0.65–1.10×) | **Critical catch:** Portable WGSL (DX12 FXC SM 5.1) measures **FP32 FMA**, whereas `llama.cpp` GPU prefill runs on **FP16/INT8 Tensor Cores or XMX** on NVIDIA/Intel Xe2 (exceeding FP32 peak while staying $0.35\text{–}0.65\times$ of native Tensor/XMX peak). On **x86-64 CPUs**, pure-CPU quantized GEMM achieves ~**0.33–0.45×** of measured L1 unpacked `int8_q4_dot` (default **`0.40`**) or **0.65–1.10×** FP32 FMA (`#22525`, `#33343`, `#30991`, `#33664`, `#22250`, `#29397`); never cite `-ngl 0` Vulkan/CUDA `pp512` runs without `-nopo 1`/`-dev none` (`#32368`). |
| **Hybrid `-ngl` Partial Offload Model** | Serial harmonic-mean latency: $T_{\text{tok}} = \frac{\alpha M_{\text{read}}}{\eta_{\text{gpu}} BW_{\text{vram}}} + \frac{(1-\alpha) M_{\text{read}}}{\eta_{\text{cpu}} BW_{\text{ram}}} + T_{\text{sync}}$ | Verified from `src/llama-model.cpp` (`i_gpu_start = max(L+1-ngl, 0)`). Explicit `-ngl` runs RAM layers on CPU and transfers only one hidden-state vector (~16–32 KB/tok) over PCIe; **WDDM shared-memory spill** is catastrophically worse because the GPU fetches weights across PCIe + page faults. |

---

## 1. Academic & Industry Primary Sources

### 1.1 McCalpin (1995) — STREAM Sustainable Memory Bandwidth
* **Primary Citations:**
  * John D. McCalpin, *"Memory Bandwidth and Machine Balance in Current High Performance Computers"*, **IEEE Computer Society Technical Committee on Computer Architecture (TCCA) Newsletter**, pp. 19–25, December 1995. Official reference page: <https://www.cs.virginia.edu/stream/ref.html>
  * John D. McCalpin, *"STREAM: Sustainable Memory Bandwidth in High Performance Computers"* (technical report & source code `stream.c`, Revision 5.10, 1991–2013): <https://www.cs.virginia.edu/stream/FTP/Code/stream.c>
* **Core Kernels & Exact Byte/FLOP Accounting (verified directly from `stream.c` lines 189–196 & 311–350):**
  For element type `STREAM_TYPE` (default `double`, 8 bytes; `float` = 4 bytes when `-DSTREAM_TYPE=float`) and array length $N = \text{STREAM\_ARRAY\_SIZE}$:

| Kernel | Operation | Reads | Writes | Minimum Bytes / Element (`bytes[]` in `stream.c`) | FLOPs / Element |
|---|---|---:|---:|---:|---:|
| **Copy** | `c[j] = a[j]` | 1 (`a`) | 1 (`c`) | $2 \times \text{sizeof}(T)$ (16 B `f64`, 8 B `f32`) | 0 |
| **Scale** | `b[j] = q * c[j]` | 1 (`c`) | 1 (`b`) | $2 \times \text{sizeof}(T)$ (16 B `f64`, 8 B `f32`) | 1 |
| **Add** | `c[j] = a[j] + b[j]` | 2 (`a,b`) | 1 (`c`) | $3 \times \text{sizeof}(T)$ (24 B `f64`, 12 B `f32`) | 1 |
| **Triad** | `a[j] = b[j] + q * c[j]` | 2 (`b,c`) | 1 (`a`) | $3 \times \text{sizeof}(T)$ (24 B `f64`, 12 B `f32`) | 2 |

  $$\text{BW}_{\text{Triad}} = \frac{3 \cdot N \cdot \text{sizeof}(T)}{t_{\min}}$$
  *(Note: `stream.c` reports `BW` using the **minimum** wall-clock elapsed time $t_{\min}$ across `NTIMES` iterations excluding iteration 0, and divides bytes by $10^6$ for decimal MB/s or $10^9$ for decimal GB/s. On write-allocate caches without non-temporal stores, the actual DRAM traffic for Copy is $3\times$ and for Triad is $4\times$, but STREAM intentionally defines effective user-visible sustainable bandwidth using the minimum required traffic $2\times$/$3\times$ — `which-model-ai` should follow the exact STREAM convention and note that LLM decode is read-dominated, so a pure read-reduction kernel or Triad is directly comparable.)*

* **Cache-Bypass Sizing Rule (verified verbatim from `stream.c` lines 59–74):**
  1. **Cache-bust rule:** *"Each array must be at least 4 times the size of the available cache memory"* — i.e., for each of the 3 arrays (`a`, `b`, `c`):
     $$\text{Size}(\text{single array}) \ge 4 \times \sum \text{LLC}_{\text{available}}$$
     (giving total working set $\ge 12 \times \sum \text{LLC}$ across the 3 arrays; `stream.c` notes 3.8× in practice due to $10^6$ vs $2^{20}$).
  2. **Timer-granularity rule:** Each timed pass must span $\ge 20$ clock ticks (wall-clock timer, never CPU-time).
  3. **Implication for `which-model-ai`:**
     * On CPUs with 4–96 MiB L3 cache (e.g., Ryzen 3 5300U = 4 MiB L3; Ryzen 7 7800X3D = 96 MiB L3), query L3 size via `GetLogicalProcessorInformationEx` and set each array $\ge \max(32\text{ MiB}, 4 \times \text{L3})$ (capped cleanly within free RAM).
     * On modern GPUs with 64–72 MiB L2 / Infinity Cache (e.g., RX 7800 XT = 64 MiB Infinity Cache, RTX 4090 = 72 MiB L2), each buffer should be $\ge 192\text{–}256\text{ MiB}$ (clamped to $\le 25\%$ of `DXGI` `LOCAL.Budget`) to avoid measuring cache bandwidth instead of VRAM bandwidth.

---

### 1.2 Williams, Waterman, & Patterson (2009) — The Roofline Model
* **Primary Citation:**
  * Samuel Williams, Andrew Waterman, and David Patterson, *"Roofline: An Insightful Visual Performance Model for Multicore Architectures"*, **Communications of the ACM**, Vol. 52, No. 4, pp. 65–76, April 2009. DOI: <https://doi.org/10.1145/1498765.1498785>
* **Core Equations:**
  * **Operational (Arithmetic) Intensity** $I$ (FLOPs per byte of off-chip DRAM/VRAM traffic):
    $$I = \frac{\text{Total FLOPs}}{\text{Total Bytes Transferred from Main Memory}} \quad [\text{FLOPs/byte}]$$
  * **Attainable Performance Ceiling** $P_{\text{attainable}}$:
    $$P_{\text{attainable}}(I) = \min\!\Big(P_{\text{peak}},\; I \cdot \beta_{\text{peak}}\Big) \quad [\text{FLOP/s}]$$
    where $P_{\text{peak}}$ is peak hardware compute throughput (FLOP/s) and $\beta_{\text{peak}}$ is peak sustainable memory bandwidth (bytes/s, measured via STREAM).
  * **Machine Balance / Ridge Point** $I^*$:
    $$I^* = \frac{P_{\text{peak}}}{\beta_{\text{peak}}} \quad [\text{FLOPs/byte}]$$
    * If $I < I^*$: kernel is **memory-bandwidth bound** (slanted roof; performance scales linearly with $\beta_{\text{peak}}$ and reducing bytes-per-weight via quantization yields direct speedup).
    * If $I \ge I^*$: kernel is **compute bound** (flat ceiling; performance scales with $P_{\text{peak}}$).
  * **Practical Machine Ridge Points (FP16 Tensor / INT8 Compute vs VRAM/RAM BW):**
    * RTX 4090: $165.2\text{ TFLOPS (FP16-FP32 acc)} / 1.008\text{ TB/s} \approx 164\text{ FLOPs/byte}$ (or $82.6 / 1.008 \approx 82$ for FP32).
    * RTX 3060 12GB: $25.5\text{ TFLOPS (FP16 Tensor)} / 0.360\text{ TB/s} \approx 71\text{ FLOPs/byte}$ ($35$ for FP32).
    * Ryzen 5 5600X (DDR4-3333, AVX2 Q4_K GEMM / raw `vpmaddubsw`): $\sim 0.7\text{–}0.85\text{ TFLOPS}$ effective e2e prefill ($\sim 3.38\text{ TOPS}$ raw `vpmaddubsw` ceiling) $/ 0.053\text{ TB/s} \approx 13\text{–}16\text{ FLOPs/byte}$ effective ($63\text{ OPs/byte}$ raw).

---

### 1.3 Pope et al. (2023) — Efficiently Scaling Transformer Inference
* **Primary Citation:**
  * Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury, Anselm Levskaya, Jonathan Heek, Kefan Xiao, Shivani Agrawal, and Jeff Dean (Google), *"Efficiently Scaling Transformer Inference"*, **Proceedings of Machine Learning and Systems (MLSys 2023)**, arXiv:2211.05102 (submitted Nov 9, 2022). URL: <https://arxiv.org/abs/2211.05102>
* **Core Equations & Insights (verified from arXiv:2211.05102 Section 2 & 3):**
  * **KV Cache Memory Footprint** (for batch size $B$, context length $S = L_{\text{input}} + L_{\text{gen}}$, layers $L$, KV heads $H_{\text{kv}}$, head dimension $d_h$, KV element size $b_{\text{kv}}$ bytes — e.g., 2 bytes for FP16/BF16, 1.0625 B for `Q8_0`, 0.5625 B for `Q4_0`):
    $$M_{\text{KV}} = 2 \cdot L \cdot B \cdot S \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{kv}} \quad [\text{bytes}]$$
    For single-user interactive local inference ($B = 1$) and FP16 KV cache ($b_{\text{kv}} = 2$, `llama.cpp` default):
    $$M_{\text{KV,per\_tok}} = 4 \cdot L \cdot H_{\text{kv}} \cdot d_h \quad [\text{bytes/token}]$$
  * **Prefill vs. Decode Dichotomy (Section 2.2):**
    * **Prefill** processes all $B \times L_{\text{input}}$ prompt tokens in a single parallel forward pass (GEMM: matrix-matrix multiplication). Weight tensors are loaded once and reused across $L_{\text{input}}$ tokens, driving operational intensity high ($I_{\text{prefill}} \propto L_{\text{input}}$) and making prefill **compute-bound**.
    * **Decode (Autoregressive Generation)** runs sequentially for $L_{\text{gen}}$ steps, processing $B$ tokens per step (GEMV: matrix-vector multiplication for $B=1$). At every single generated token, the hardware must stream **all active weights** plus the **accumulated KV cache** ($S_{\text{avg}}$ tokens) from off-chip memory, making decode strictly **memory-bandwidth bound**.
    * **MQA / GQA Impact:** Reducing $H_{\text{kv}}$ relative to $H_q$ shrinks both KV cache capacity and per-token KV read traffic by $H_q / H_{\text{kv}}$ (e.g., 4×–8× for modern GQA models), enabling 32×–64× longer contexts before KV bandwidth overtakes weight bandwidth.
  * **FLOPs per Token Approximation:** For a dense Transformer with $P_{\text{active}}$ non-embedding parameters, linear projections require $2 \cdot P_{\text{active}}$ FLOPs per token (1 multiply + 1 add per parameter = 2 FLOPs per MAC), plus attention score/value projections $4 \cdot L \cdot S \cdot d_{\text{model}}$ FLOPs per token (small for $S \le 4096$, significant at $S \ge 32768$).

---

### 1.4 Yuan et al. (2024) — LLM Inference Unveiled: Survey and Roofline Model Insights
* **Primary Citation:**
  * Zhihang Yuan, Yuzhang Shang, Yang Zhou, Zhen Dong, Zhe Zhou, Chenhao Xue, Bingzhe Wu, Zhikai Li, Qingyi Gu, Yong Jae Lee, Yan Yan, Beidi Chen, Guangyu Sun, and Kurt Keutzer, *"LLM Inference Unveiled: Survey and Roofline Model Insights"*, **arXiv:2402.16363** (v1 Feb 26, 2024; v6 May 1, 2024). URL: <https://arxiv.org/abs/2402.16363> | Companion tool `LLM-Viewer`: <https://github.com/hahnyuan/LLM-Viewer>
* **Core Roofline Equations & Empirical Layer Analysis (verified from Section 2.2 & Table 1 of arXiv:2402.16363):**
  * **MAC Accounting:** Each Multiply-Accumulate (MAC) = 2 OPs (FLOPs).
  * **Single-Batch Decode Operational Intensity:** For weight precision $b_w$ bytes/weight and batch size $B = 1$, a linear projection of $W$ parameters performs $2W$ OPs and reads $b_w W$ bytes:
    $$I_{\text{decode}}(B=1) \approx \frac{2W}{b_w W} = \frac{2}{b_w} \quad [\text{OPs/byte}]$$
    * For FP16 ($b_w = 2$ B): $I_{\text{decode}} = \mathbf{1.0\text{ OPs/byte}}$ (verified verbatim in Table 1 for Llama-2-7B on NVIDIA A6000: `q/k/v/o_proj`, `gate/up/down_proj` all show `AI = 1`, `Bound = memory`, capped at `768 GOPS` on a `155 TFLOPS` GPU!).
    * For Q4_K_M ($b_w \approx 0.61$ B): $I_{\text{decode}} \approx \mathbf{3.3\text{ OPs/byte}}$ — still **10×–50× below** consumer GPU and CPU ridge points $I^*$ (~35–165 OPs/byte)!
  * **Prefill Operational Intensity ($S = 2048, B = 1$, Table 1 Llama-2-7B on A6000):**
    * Linear projections `q/k/v/o_proj`: `AI = 1024 OPs/byte`, `Bound = compute` (`155 TFLOPS`).
    * FFN `gate/up/down_proj`: `AI = 1215 OPs/byte`, `Bound = compute` (`155 TFLOPS`).
    * Attention `qk_matmul` / `sv_matmul`: `AI = 114 OPs/byte`, `Bound = memory` (`87 TFLOPS`).
  * **Roofline Latency Formulations for `which-model-ai`:**
    * **Decode throughput (Tokens/sec):**
      $$\text{TPS}_{\text{decode}} = \min\!\left(\frac{\eta_{\text{bw}} \cdot \text{BW}_{\text{eff}}}{M_{\text{active\_weights}} + M_{\text{KV\_read}}(S_{\text{eval}})},\;\; \frac{C_{\text{eff}}}{2 \cdot P_{\text{active}}}\right)$$
      where for $B=1$, the memory-bandwidth term strictly governs on all real consumer hardware.
    * **Prefill throughput (Tokens/sec) & TTFT (seconds):**
      $$\text{TPS}_{\text{prefill}} = \min\!\left(\frac{C_{\text{eff}}}{2 \cdot P_{\text{active}} + 2 \cdot L \cdot S_{\text{prompt}} \cdot H_q \cdot d_h},\;\; \frac{\eta_{\text{bw}} \cdot \text{BW}_{\text{eff}} \cdot S_{\text{prompt}}}{M_{\text{active\_weights}}}\right), \qquad \text{TTFT} = \frac{S_{\text{prompt}}}{\text{TPS}_{\text{prefill}}}$$
      *(Note: For causal self-attention over prompt length $S_{\text{prompt}}$, total attention FLOPs across the prompt is $\frac{1}{2} \cdot 4 L S_{\text{prompt}}^2 H_q d_h = 2 L S_{\text{prompt}}^2 H_q d_h$, i.e. $2 L S_{\text{prompt}} H_q d_h$ FLOPs per prompt token.)*

---

### 1.5 MLCommons / MLPerf Inference LLM Latency Metrics & Human Reading Speed
* **Primary Sources:**
  * MLCommons Inference Rules (`inference_rules.adoc`, official repository): <https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc>
  * Marc Brysbaert, *"How many words do we read per minute? A review and meta-analysis of reading rate"*, **Journal of Memory and Language**, Vol. 109, 104047, December 2019. DOI: <https://doi.org/10.1016/j.jml.2019.104047>
* **Official MLPerf Metric Definitions (verbatim from `inference_rules.adoc` footnote `llm_ttft_tpot`):**
  * **TTFT (Time to First Token):** Measures the latency from prompt submission to generation of the first output token (dominated by prompt prefill).
  * **TPOT (Time Per Output Token):** Measures the average interval between all subsequent generated output tokens:
    $$\text{TPOT} = \frac{T_{\text{E2E}} - \text{TTFT}}{N_{\text{out}} - 1}, \qquad \text{TPS}_{\text{stream}} = \frac{1}{\text{TPOT}}$$
* **Verified MLPerf Inference Official Latency Bounds (`inference_rules.adoc` lines 266–271, p99 constraints):**

| MLPerf Benchmark Model | Category | Max TTFT | Max TPOT | Equivalent Min Per-Stream TPS |
|---|---|---:|---:|---:|
| **Llama 3.1 8B** (Summarization) | Conversational | 2000 ms | 100 ms | **10.0 tok/s** |
| **Llama 3.1 8B** (Summarization) | Interactive | 500 ms | 30 ms | **33.3 tok/s** |
| **Llama 2 70B** (QA) | Conversational | 2000 ms | 200 ms | **5.0 tok/s** |
| **Llama 2 70B** (QA) | Interactive | 450 ms | 40 ms | **25.0 tok/s** |
| **Mixtral 8x7B** (QA/Math/Code) | Server | 2000 ms | 200 ms | **5.0 tok/s** |
| **Llama 3.1 405B** (Text Gen) | Server / Interactive | 6000 / 4500 ms | 175 / 80 ms | **5.7 / 12.5 tok/s** |
| **DeepSeek-R1** (Reasoning) | Server / Interactive | 2000 / 1500 ms | 80 / 15 ms | **12.5 / 66.7 tok/s** |

* **Human Reading Speed Grounding (Brysbaert 2019):**
  * Meta-analysis of 190 studies ($n = 18{,}573$ adults): average silent reading rate is **238 words/min** (non-fiction; typical range 175–300 wpm) and **260 words/min** (fiction; range 200–320 wpm).
  * Using standard English BPE tokenization (~1.33 tokens/word, i.e., ~0.75 words/token):
    $$\text{Human Silent Reading Rate} \approx \frac{238 \times 1.33}{60} \approx \mathbf{5.3\text{ tok/s}} \quad (\text{range } 3.9\text{–}7.1\text{ tok/s})$$
  * **Grounded UX Rating Tiers for `which-model-ai`:**
    * `< 4 tok/s`: **Slow / Painful** (lags behind average human reading speed; below MLPerf 200 ms TPOT floor).
    * `4–10 tok/s`: **Usable / Reading Speed** (matches human reading speed 238–260 wpm & MLPerf Conversational 70B/8B floor of 5–10 tok/s).
    * `10–25 tok/s`: **Smooth / Interactive** (2×–5× faster than reading; bridges MLPerf 405B/70B Interactive tiers).
    * `>= 25–33+ tok/s`: **Fast / Instant** (meets MLPerf Llama-2-70B Interactive 25 tok/s & Llama-3.1-8B Interactive 33.3 tok/s; ideal for coding & chain-of-thought reasoning).

---

## 2. Exact GGUF Quantization Bitrates & `llama.cpp` Runtime Overhead

### 2.1 Pure Block-Level Bitrates (Verified from `ggml/src/ggml-common.h` & `ggml/src/ggml.c`)
Primary sources:
* <https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h> (lines 89–385)
* <https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml.c> (`type_traits`)

| GGML Type | Super-Block / Block Size (`QK`) | Exact C Struct Layout (`ggml-common.h`) | Bytes / Block (`sizeof`) | Exact Pure `bpw` | Exact Pure Bytes / Param |
|---|---:|---|---:|---:|---:|
| **`F16`** / `BF16` | 1 | `ggml_fp16_t` (2 B) | 2 B | **16.0000** | 2.00000 B |
| **`Q8_0`** | 32 (`QK8_0`) | `ggml_half d` (2 B) + `int8_t qs[32]` (32 B) | 34 B | **8.5000** | 1.06250 B |
| **`Q6_K`** | 256 (`QK_K`) | `ql[128]` + `qh[64]` + `int8_t scales[16]` + `ggml_half d` (2 B) | 210 B | **6.5625** | 0.82031 B |
| **`Q5_K`** | 256 (`QK_K`) | `d, dmin` (4 B) + `scales[12]` + `qh[32]` + `qs[128]` | 176 B | **5.5000** | 0.68750 B |
| **`Q4_K`** | 256 (`QK_K`) | `d, dmin` (4 B) + `scales[12]` + `qs[128]` | 144 B | **4.5000** | 0.56250 B |
| **`Q3_K`** | 256 (`QK_K`) | `hmask[32]` + `qs[64]` + `scales[12]` + `ggml_half d` (2 B) | 110 B | **3.4375** | 0.42969 B |
| **`Q4_0`** *(bench ref)* | 32 (`QK4_0`) | `ggml_half d` (2 B) + `uint8_t qs[16]` (16 B) | 18 B | **4.5000** | 0.56250 B |

### 2.2 CRITICAL FINDING: Mixed-Quantization Presets (`Q4_K_M`, `Q3_K_M`) vs Pure Block `bpw`
Primary source: <https://github.com/ggml-org/llama.cpp/blob/master/src/llama-quant.cpp> (`llama_tensor_get_type_impl`, lines 518–785)

Unless `--pure` is passed to `llama-quantize`, K-quant presets (`Q4_K_M`, `Q3_K_M`) do **not** quantize every tensor to `GGML_TYPE_Q4_K` or `GGML_TYPE_Q3_K`. Specifically, `llama_tensor_get_type_impl()` defines:
```cpp
auto use_more_bits = [](const int i_layer, const int n_layers) -> bool {
    return i_layer < n_layers / 8 || i_layer >= 7 * n_layers / 8 || (i_layer - n_layers / 8) % 3 == 2;
};
```
*(True for exactly ~50% of all layers: first 1/8, last 1/8, and 1/3 of the middle 3/4.)*

Promotion rules verified in `src/llama-quant.cpp`:
* **All presets except `Q8_0` (`Q6_K`, `Q4_K_M`, `Q3_K_M`):** `output.weight` (and `token_embd.weight` whenever `tie_word_embeddings == true`) is promoted to **`Q6_K`** (or `Q8_0` if row width isn't divisible by 256). All 1D RMSNorm/LayerNorm weights remain unquantized `F32`.
* **`Q4_K_M` (`LLAMA_FTYPE_MOSTLY_Q4_K_M`):** Default `Q4_K` (4.50 bpw), EXCEPT:
  * `output.weight` (and tied `token_embd`) $\rightarrow$ **`Q6_K`** (6.5625 bpw)
  * `attn_v` and `ffn_down` in `use_more_bits()` layers (~50% of layers) $\rightarrow$ **`Q6_K`** (6.5625 bpw)
  * `attn_qkv` (fused architectures like Phi-3/4) $\rightarrow$ **`Q5_K`** (5.50 bpw)
  * 70B models (`LLM_TYPE_70B`): remaining `attn_v` promoted to `Q5_K`; 8-expert MoE (`Mixtral-8x7B`): `attn_k`/`attn_v` promoted to `Q8_0`, `attn_output` to `Q5_K`.
* **`Q3_K_M` (`LLAMA_FTYPE_MOSTLY_Q3_K_M`):** Default `Q3_K` (3.4375 bpw), EXCEPT:
  * `output.weight` (and tied `token_embd`) $\rightarrow$ **`Q6_K`**
  * `attn_v`: first 2 layers $\rightarrow$ **`Q5_K`**, remaining layers $\rightarrow$ **`Q4_K`**
  * `attn_output` & `attn_qkv` $\rightarrow$ **`Q4_K`**
  * `ffn_down`: first $L/16$ layers $\rightarrow$ **`Q5_K`**, remaining layers $\rightarrow$ **`Q4_K`** (huge impact because `ffn_down` is ~1/3 of all FFN weights!)

#### Empirical File-Level Effective `bpw` Verification (Direct Hugging Face GGUF File Sizes)
Calculated as $\text{bpw}_{\text{eff}} = \frac{\text{FileSizeBytes} \times 8}{\text{ExactParamCount}}$ across 7 primary GGUF repositories on Hugging Face:

| Model (Exact Params) | `F16` | `Q8_0` | `Q6_K` | `Q4_K_M` | `Q3_K_M` | GGUF Source Repo |
|---|---:|---:|---:|---:|---:|---|
| **Llama-3.1-8B** (8.030B) | — | 8.509 | 6.571 | **4.902** (4.92 GB) | **4.004** (4.02 GB) | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` |
| **Qwen3-8B** (8.191B) | — | 8.507 | 6.569 | **4.911** (5.03 GB) | — | `Qwen/Qwen3-8B-GGUF` |
| **Gemma-2-9B** (9.242B, tied 256k vocab) | — | 8.507 | 6.569 | **4.987** (5.76 GB) | **4.122** (4.76 GB) | `bartowski/gemma-2-9b-it-GGUF` |
| **Qwen2.5-14B** (14.770B) | 16.004 | 8.505 | 6.567 | **4.868** (8.99 GB) | **3.975** (7.34 GB) | `bartowski/Qwen2.5-14B-Instruct-GGUF` |
| **Mistral-Small-24B** (23.572B) | — | 8.503 | 6.566 | **4.865** (14.33 GB) | **3.894** (11.47 GB) | `bartowski/Mistral-Small-24B-Instruct-2501-GGUF` |
| **Qwen3-30B-A3B MoE** (30.532B) | — | 8.511 | 6.575 | **4.862** (18.56 GB) | **3.855** (14.71 GB) | `unsloth/Qwen3-30B-A3B-GGUF` |
| **Llama-3.3-70B** (70.554B) | — | — | — | **4.821** (42.52 GB) | **3.886** (34.27 GB) | `bartowski/Llama-3.3-70B-Instruct-GGUF` |
| **Pure `ggml-common.h` Block `bpw`** | *16.000* | *8.500* | *6.563* | *4.500 (`Q4_K`)* | *3.438 (`Q3_K`)* | `ggml/src/ggml-common.h` |
| **Recommended `which-model-ai` Constant** | **16.01** | **8.51** | **6.57** | **4.87** | **3.96** | Median across 7B–70B models (+0.08 bpw for tied 256k-vocab Gemma) |

> **Impact:** Using naive pure-block `4.50 bpw` for `Q4_K_M` or `3.44 bpw` for `Q3_K_M` underestimates actual GGUF VRAM & bandwidth demand by **8.2%** and **15.2%** respectively (e.g., predicting 4.52 GB instead of 4.92 GB on Llama-3.1-8B Q4_K_M, or 39.68 GB instead of 42.52 GB on Llama-3.3-70B Q4_K_M — enough to cause false "Fits" predictions!).

### 2.3 Realistic `llama.cpp` Runtime Memory Overhead
Primary sources:
* `src/llama-context.cpp` (`sched_reserve`, default `n_batch = 2048`, `n_ubatch = 512`): <https://github.com/ggml-org/llama.cpp/blob/master/src/llama-context.cpp>
* `common/common.h` (`fit_params_target = 1024 * 1024 * 1024` bytes = **1024 MiB** default headroom per device for `--fit`): <https://github.com/ggml-org/llama.cpp/blob/master/common/common.h>
* `common/arg.cpp` (`--fit-target` / `--fit-ctx` defaults): <https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp>
* Real logged `llama.cpp` buffer allocations from GitHub issues `#31911`, `#31670`, `#34434`, `#34452`:
  * `#31911` (ROCm0, small/medium model): `compute buffer size = 474–652 MiB`
  * `#31670` (CUDA0, ~27 GB model): `CUDA0 compute buffer size = 653.02–767.75 MiB`
  * `#34434` (SYCL0, huge 62 GB KV): `SYCL0 compute buffer size = 1262.27 MiB` (`SYCL_Host compute buffer = 73 MiB`)

**Total Runtime Memory Decomposition in `llama.cpp`:**
$$M_{\text{total}} = M_{\text{weights}} + M_{\text{KV}}(C) + M_{\text{compute\_buf}}(P, C, n_{\text{ubatch}}) + M_{\text{runtime\_ctx}}$$
1. **`M_weights` (Model Buffer):** Matches GGUF tensor payload ($\approx P_{\text{total}} \cdot \text{bpw}_{\text{eff}} / 8$), plus ~5–25 MiB GGUF header & tokenizer vocabulary metadata.
2. **`M_KV(C)` (KV Cache Buffer):** Exact architecture formula (see Section 3); at default `f16` KV (`-ctk f16 -ctv f16`).
3. **`M_compute_buf` (Compute Graph Scratchpad):** Reserved at context creation by `sched_reserve()` for the worst-case `n_ubatch` (default `512` tokens) prefill graph, holding intermediate activations (`[n_ubatch, vocab_size]` logits in FP32 + FFN intermediate activations + attention scores when Flash Attention is off). Empirically scales as:
   * At `n_ubatch = 512`, `fa = on`, `C <= 8192`: **~300–550 MiB** for 3B–14B models (large 150k–262k vocabularies like Qwen/Gemma/Phi-4 allocate $512 \times 256{,}000 \times 4\text{ B} \approx 512\text{ MiB}$ for logits alone if not restricted to `n_outputs_max = 1`!), **~600–850 MiB** for 24B–70B models.
   * Without Flash Attention (`-fa off`), attention score scratch adds $4 \cdot H_q \cdot n_{\text{ubatch}} \cdot C$ bytes (e.g., ~256 MiB at $C=4096$, ~1 GiB at $C=16384$!).
4. **`M_runtime_ctx` (Driver / Backend / OS Reserve):**
   * Discrete GPU (CUDA / Vulkan / DirectML on Windows WDDM): **~250–500 MiB** CUDA/Vulkan driver context + WDDM display compositor headroom.
   * **Recommended Unified Formula for `which-model-ai`:**
     $$M_{\text{overhead}}(\text{GiB}) = \begin{cases} 0.85 + 0.015 \cdot P_B & \text{Discrete GPU (clamped } 0.90\text{–}1.60\text{ GiB; aligns with llama.cpp 1.0 GiB }\texttt{--fit-target}\text{)} \\ 0.65 + 0.012 \cdot P_B & \text{iGPU / UMA (Windows DXGI LOCAL.Budget already excludes OS/DWM base)} \\ 0.45 + 0.010 \cdot P_B & \text{CPU-only System RAM} \end{cases}$$
     *(At 8B on dGPU: $0.97\text{ GiB}$; at 32B: $1.33\text{ GiB}$; at 70B: $1.60\text{ GiB}$ — closely tracking observed `compute buffer size` + driver context + `llama.cpp`'s own 1024 MiB safety margin.)*

---

## 3. Verified Open-Weight Model Registry (Initial 26 Flagship Models; Expanded to 70 in `data/models.json`)

All parameter counts (`safetensors.total`) and architectural hyperparameters below were verified directly via live fetches from Hugging Face `/api/models/<repo>` and `config.json` (`raw/main/config.json`) on 2026-12-15. For gated Meta Llama 3.x and Google Gemma 2/3 repositories (where `/api/models/<repo>` still returns exact `safetensors.total` publicly while `raw/main/config.json` returns HTTP 401), `config.json` fields were verified verbatim from the official ungated `unsloth/*` mirror repositories (byte-identical upstream configs) and cross-checked against official model cards & technical reports.

### 3.1 Master Verified Model Table

| # | Model Repo ID | Arch | Total Params (B) | Active Params (B) | $L$ | $H_q$ | $H_{\text{kv}}$ | `head_dim` (source) | Max Ctx (`config.json`) | Vocab / Tied | KV FP16 @ 4096 ctx (MiB) | Special Attention / Notes | Primary Source URL |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|---|---:|---|---|
| 1 | `meta-llama/Llama-3.2-1B-Instruct` | Dense | 1.236 | 1.236 | 16 | 32 | 8 | **64** (explicit) | 131,072 | 128,256 / Yes | **128.0** | Standard GQA (4:1) | [HF](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) / [cfg](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct/raw/main/config.json) |
| 2 | `Qwen/Qwen2.5-1.5B-Instruct` | Dense | 1.544 | 1.544 | 28 | 12 | 2 | **128** (1536/12) | 32,768 | 151,936 / Yes | **112.0** | Aggressive GQA (6:1) | [config.json](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/raw/main/config.json) |
| 3 | `google/gemma-2-2b-it` | Dense | 2.614 | 2.614 | 26 | 8 | 4 | **256** (explicit! ≠288) | 8,192 | 256,000 / Yes | **416.0** | SWA 1:1 (`sw=4096`); at 4k SWA=full | [HF](https://huggingface.co/google/gemma-2-2b-it) / [cfg](https://huggingface.co/unsloth/gemma-2-2b-it/raw/main/config.json) |
| 4 | `Qwen/Qwen2.5-3B-Instruct` | Dense | 3.086 | 3.086 | 36 | 16 | 2 | **128** (2048/16) | 32,768 | 151,936 / Yes | **144.0** | Aggressive GQA (8:1) | [config.json](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/raw/main/config.json) |
| 5 | `meta-llama/Llama-3.2-3B-Instruct` | Dense | 3.213 | 3.213 | 28 | 24 | 8 | **128** (explicit) | 131,072 | 128,256 / Yes | **448.0** | Standard GQA (3:1) | [HF](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) / [cfg](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct/raw/main/config.json) |
| 6 | `microsoft/Phi-4-mini-instruct` | Dense | 3.836 | 3.836 | 32 | 24 | 8 | **128** (3072/24) | 131,072 | 200,064 / Yes | **512.0** | Fused QKV (`Phi3ForCausalLM`) | [config.json](https://huggingface.co/microsoft/Phi-4-mini-instruct/raw/main/config.json) |
| 7 | `google/gemma-3-4b-it` | Dense | 3.88 text (4.30 MM) | 3.88 text | 34 | 8 | 4 | **256** (explicit! ≠320) | 131,072 | 262,208 / Yes | **196.0** (SWA) / 544 full | **5:1 SWA** (`sw=1024`, 5 global + 29 local); ~0.42B SigLIP vision tower excluded in text GGUF | [HF](https://huggingface.co/google/gemma-3-4b-it) / [cfg](https://huggingface.co/unsloth/gemma-3-4b-it/raw/main/config.json) |
| 8 | `Qwen/Qwen3-4B` | Dense | 4.022 | 4.022 | 36 | 32 | 8 | **128** (explicit! ≠80) | 40,960 | 151,936 / Yes | **576.0** | Explicit `head_dim=128` > `D/H=80` | [config.json](https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json) |
| 9 | `mistralai/Mistral-7B-Instruct-v0.3` | Dense | 7.248 | 7.248 | 32 | 32 | 8 | **128** (4096/32) | 32,768 | 32,768 / No | **512.0** | Full GQA (4:1; no SWA in v0.3) | [config.json](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/raw/main/config.json) |
| 10 | `Qwen/Qwen2.5-7B-Instruct` | Dense | 7.616 | 7.616 | 28 | 28 | 4 | **128** (3584/28) | 32,768 | 152,064 / No | **224.0** | Aggressive GQA (7:1); 131k w/ YaRN | [config.json](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/raw/main/config.json) |
| 11 | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | Dense | 7.616 | 7.616 | 28 | 28 | 4 | **128** (3584/28) | 131,072 | 152,064 / No | **224.0** | Reasoning distill on Qwen2.5-Math-7B | [config.json](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B/raw/main/config.json) |
| 12 | `meta-llama/Llama-3.1-8B-Instruct` | Dense | 8.030 | 8.030 | 32 | 32 | 8 | **128** (explicit) | 131,072 | 128,256 / No | **512.0** | Standard GQA (4:1) | [HF](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) / [cfg](https://huggingface.co/unsloth/Meta-Llama-3.1-8B-Instruct/raw/main/config.json) |
| 13 | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` | Dense | 8.030 | 8.030 | 32 | 32 | 8 | **128** (4096/32) | 131,072 | 128,256 / No | **512.0** | Reasoning distill on Llama-3.1-8B | [config.json](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/raw/main/config.json) |
| 14 | `Qwen/Qwen3-8B` | Dense | 8.191 | 8.191 | 36 | 32 | 8 | **128** (explicit) | 40,960 | 151,936 / No | **576.0** | Standard GQA (4:1) | [config.json](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) |
| 15 | `google/gemma-2-9b-it` | Dense | 9.242 | 9.242 | 42 | 16 | 8 | **256** (explicit! ≠224) | 8,192 | 256,000 / Yes | **1,344.0** | SWA 1:1 (`sw=4096`); at 8k = 2016 MiB | [HF](https://huggingface.co/google/gemma-2-9b-it) / [cfg](https://huggingface.co/unsloth/gemma-2-9b-it/raw/main/config.json) |
| 16 | `google/gemma-3-12b-it` | Dense | 11.77 text (12.19 MM) | 11.77 text | 48 | 16 | 8 | **256** (explicit! ≠240) | 131,072 | 262,208 / Yes | **576.0** (SWA) / 1,536 full | **5:1 SWA** (`sw=1024`, 8 global + 40 local) | [HF](https://huggingface.co/google/gemma-3-12b-it) / [cfg](https://huggingface.co/unsloth/gemma-3-12b-it/raw/main/config.json) |
| 17 | `microsoft/phi-4` | Dense | 14.660 | 14.660 | 40 | 40 | 10 | **128** (5120/40) | 16,384 | 100,352 / No | **800.0** | GQA (4:1, `H_kv=10`!), 16k native ctx | [config.json](https://huggingface.co/microsoft/phi-4/raw/main/config.json) |
| 18 | `Qwen/Qwen2.5-14B-Instruct` | Dense | 14.770 | 14.770 | 48 | 40 | 8 | **128** (5120/40) | 32,768 | 152,064 / No | **768.0** | GQA (5:1); DeepSeek-R1-Distill-Qwen-14B shares exact geometry (`ctx=131k`) | [config.json](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/raw/main/config.json) |
| 19 | `Qwen/Qwen3-14B` | Dense | 14.768 | 14.768 | 40 | 40 | 8 | **128** (explicit) | 40,960 | 151,936 / No | **640.0** | Fewer layers ($L=40$ vs 48 in Qwen2.5-14B) | [config.json](https://huggingface.co/Qwen/Qwen3-14B/raw/main/config.json) |
| 20 | `deepseek-ai/DeepSeek-V2-Lite-Chat` | **MoE (64E/6A+2S)** | 15.706 | **2.4** | 27 | 16 | 16 | **MLA** (`kv_lora=512`, `rope=64`) | 163,840 | 102,400 / No | **121.5** (MLA!) | **Multi-head Latent Attention** ($7.1\times$ smaller KV than MHA); 2.4B active per model card & arXiv:2405.04434 | [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/raw/main/config.json) |
| 21 | `mistralai/Mistral-Small-24B-Instruct-2501` | Dense | 23.572 | 23.572 | 40 | 32 | 8 | **128** (explicit! ≠160) | 32,768 | 131,072 / No | **640.0** | Explicit `head_dim=128` < `D/H=160` | [config.json](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/raw/main/config.json) |
| 22 | `google/gemma-3-27b-it` | Dense | 27.01 text (27.43 MM) | 27.01 text | 62 | 32 | 16 | **128** (explicit! ≠168) | 131,072 | 262,208 / Yes | **736.0** (SWA) / 1,984 full | **5:1 SWA** (`sw=1024`, 10 global + 52 local) | [HF](https://huggingface.co/google/gemma-3-27b-it) / [cfg](https://huggingface.co/unsloth/gemma-3-27b-it/raw/main/config.json) |
| 23 | `Qwen/Qwen3-30B-A3B` | **MoE (128E/8A)** | 30.532 | **3.3** | 48 | 32 | 4 | **128** (explicit! ≠64) | 40,960 | 151,936 / No | **384.0** | Sparse MoE (3.3B active per model card); explicit `head_dim=128` | [config.json](https://huggingface.co/Qwen/Qwen3-30B-A3B/raw/main/config.json) |
| 24 | `Qwen/Qwen2.5-32B-Instruct` | Dense | 32.764 | 32.764 | 64 | 40 | 8 | **128** (5120/40) | 32,768 | 152,064 / No | **1,024.0** | Qwen3-32B (`32.762B`, `H=64, H_kv=8, hd=128`) & DeepSeek-R1-Distill-Qwen-32B (`ctx=131k`) share identical KV (1024 MiB @ 4k) | [config.json](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/raw/main/config.json) |
| 25 | `mistralai/Mixtral-8x7B-Instruct-v0.1` | **MoE (8E/2A)** | 46.703 | **12.9** | 32 | 32 | 8 | **128** (4096/32) | 32,768 | 32,000 / No | **512.0** | 12.9B active verified in Jiang et al. (2024), arXiv:2401.04088 | [config.json](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1/raw/main/config.json) |
| 26 | `meta-llama/Llama-3.3-70B-Instruct` | Dense | 70.554 | 70.554 | 80 | 64 | 8 | **128** (explicit) | 131,072 | 128,256 / No | **1,280.0** | Standard GQA (8:1); Qwen2.5-72B (`72.706B`) has identical `(L=80, H_kv=8, hd=128)` -> 1280 MiB @ 4k | [HF](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct) / [cfg](https://huggingface.co/unsloth/Llama-3.3-70B-Instruct/raw/main/config.json) |

*(Additional verified variants from our live fetch available as drop-in entries: `google/gemma-2-27b-it` [`27.227B`, `L=46, H=32, H_kv=16, hd=128, sw=4096, ctx=8192`], `Qwen/Qwen3-32B` [`32.762B`, `L=64, H=64, H_kv=8, hd=128, ctx=40960`], `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` [`14.770B`, `L=48, H=40, H_kv=8, hd=128, ctx=131072`], `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` [`32.764B`, `L=64, H=40, H_kv=8, hd=128, ctx=131072`], `Qwen/Qwen2.5-72B-Instruct` [`72.706B`, `L=80, H=64, H_kv=8, hd=128, ctx=32768`].)*

### 3.2 Exact KV Cache Formulas for Non-Standard Attention Variants
In `llama.cpp` (`src/llama-kv-cache.cpp` & `src/llama-kv-cache-iswa.cpp`), three distinct KV cache memory formulas occur across our registry:

1. **Standard Dense / MoE GQA** (Llama 3.x, Qwen2.5, Qwen3, Mistral, Mixtral, Phi-4):
   $$M_{\text{KV}}(C) = 2 \cdot L \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{kv}} \cdot C$$
2. **Interleaved Sliding-Window Attention (ISWA — Gemma 2 & Gemma 3, implemented in `llama_kv_cache_iswa`):**
   With $L_{\text{global}}$ global-attention layers and $L_{\text{local}} = L - L_{\text{global}}$ sliding-window layers capped at window $W$:
   $$M_{\text{KV,ISWA}}(C) = 2 \cdot H_{\text{kv}} \cdot d_h \cdot b_{\text{kv}} \cdot \Big(L_{\text{global}} \cdot C + L_{\text{local}} \cdot \min(C, W)\Big)$$
   * **Gemma 3** (`sliding_window_pattern = 6`, $W = 1024$, arXiv:2503.19786): every 6th layer (5, 11, 17, ...) is global ($L_{\text{global}} = \lfloor L / 6 \rfloor$: 5 for 4B, 8 for 12B, 10 for 27B). At $C = 4096$, Gemma 3 12B requires only **576 MiB** instead of 1,536 MiB (2.67× smaller); at $C = 32768$, **2.38 GiB** instead of 12.0 GiB (**5.0× smaller**)!
   * **Gemma 2** (alternating 1:1, $W = 4096$): $L_{\text{global}} = L / 2$, $L_{\text{local}} = L / 2$. At $C \le 4096$, ISWA equals full KV; at $C = 8192$, it saves 25%.
3. **Multi-head Latent Attention (MLA — DeepSeek-V2-Lite, arXiv:2405.04434):**
   Instead of storing $2 \cdot H_{\text{kv}} \cdot d_h$ elements per token per layer, MLA caches only the compressed latent vector (`kv_lora_rank` = 512) plus the decoupled RoPE key (`qk_rope_head_dim` = 64):
   $$M_{\text{KV,MLA}}(C) = L \cdot \big(d_{\text{kv\_lora}} + d_{\text{qk\_rope}}\big) \cdot b_{\text{kv}} \cdot C = 27 \times (512 + 64) \times 2 \times C = 31{,}104 \cdot C \text{ bytes}$$
   At $C = 4096$: **121.5 MiB** (vs 864 MiB if naively computed as MHA with $H_{\text{kv}}=16, d_h=128$ — a **7.1×** reduction!).

### 3.3 Canonical GQA KV-Cache Scaling Curve for Abstract LPR (LLM Parameter Rating)
To evaluate whether an abstract, model-agnostic **LPR** (maximum runnable parameter count $P_B$ in billions at a target quantization and context $C$) admits a clean closed-form KV cache curve $\text{KV}(P_B)$, we performed log-log ordinary least-squares regression over all verified dense models in our registry:

| Subset | $n$ | Power-Law Fit $\text{KV}_{\text{FP16}}\text{ (KiB/tok)}$ | $R^2$ (log-log) | Canonical $\sqrt{P_B}$ Fit | Max Rel. Error |
|---|---:|---|---:|---|---:|
| **Pure Dense GQA** (Llama 3.x, Qwen2.5/3, Mistral, Phi-4) | 18 | $36.31 \cdot P_B^{0.5489}$ | **0.7563** | $\mathbf{40.54 \cdot \sqrt{P_B}}$ KiB/tok ($\approx 162 \sqrt{P_B}$ MiB @ 4k) | 97.6% (Qwen2.5-7B outlier: 56 vs 112) |
| **All Dense incl. Gemma 2/3 (full un-windowed)** | 24 | $42.02 \cdot P_B^{0.5641}$ | 0.6483 | $48.59 \cdot \sqrt{P_B}$ KiB/tok | 135.9% |

> **2027-01-01 Expanded Registry Check (`n = 48` Dense `standard_gqa`, `0.135B–72.706B` in `data/models.json`):** Re-evaluating `40.5 * sqrt(P_B)` across all 48 dense GQA entries gives log-log `R^2 = 0.5449`, MAPE = `42.81%`, and `actual / pred` spread `0.322x–3.624x` (`GLM-4-9B-0414`: `40.0` vs `124.2` KiB/tok, `+210.4%`; `SmolLM2-1.7B-Instruct`: `192.0` vs `53.0` KiB/tok, `-72.4%`). An OLS power-law refit (`44.70 * P_B^0.4480`) yields log-log `R^2 = 0.5525` (`44.42%` MAPE) and does not eliminate the spread because `num_kv_heads` varies widely (`2` to `32`). The `40.5` coefficient is therefore retained as the LPR v1.0 abstract baseline with explicit CLI/documentation disclosure at long contexts (`>= 16K`), while per-model table rows always use exact `config.json` KV geometry.

* **Why $\propto \sqrt{P_B}$ emerges physically:** Across modern open-weight GQA families from 3B to 72B (Llama 3.2-3B, Llama 3.1-8B, Llama 3.3-70B, Qwen3-4B/8B/14B/32B, Qwen2.5-14B/32B/72B, Mistral-7B/24B, Phi-4-mini), architects almost universally fix `H_kv = 8` and `head_dim = 128` (`4 KiB/tok/layer`), while transformer depth scales roughly as $L \approx 11 \cdot P_B^{0.48}$ ($L = 28\text{–}36$ at 3–8B, $40\text{–}48$ at 14–24B, $64$ at 32B, $80$ at 70B).
* **Fit Check Against Mainstream Models (`40.5 * sqrt(P_B)` -> `0.158 * sqrt(P_B)` GiB @ 4096 ctx):**
  * 3B: predicts `281 MiB` (actual: Qwen2.5-3B `144 MiB`, Llama-3.2-3B `448 MiB`)
  * 8B: predicts `458 MiB` (actual: Llama-3.1-8B `512 MiB`, Qwen3-8B `576 MiB`, Qwen2.5-7B `224 MiB`)
  * 14B: predicts `607 MiB` (actual: Qwen3-14B `640 MiB`, Qwen2.5-14B `768 MiB`, Phi-4 `800 MiB`)
  * 32B: predicts `917 MiB` (actual: Qwen2.5/3-32B `1,024 MiB`)
  * 70B: predicts `1,357 MiB` (actual: Llama-3.3-70B `1,280 MiB`, Qwen2.5-72B `1,280 MiB`)
* **Recommendation:** Use $\text{KV}_{\text{FP16,LPR}}(P_B, C) = 40.5 \cdot \sqrt{P_B} \cdot \frac{C}{1024 \cdot 1024}\text{ GiB} \approx 0.158 \cdot \sqrt{P_B} \cdot \frac{C}{4096}\text{ GiB}$ for the **abstract LPR solver** (making the memory-fit equation a clean quadratic in $\sqrt{P_B}$ with exact closed-form root!), while **always** using each model's exact verified `(L, H_kv, head_dim, SWA, MLA)` formula in the **Model Registry table**.

### 3.4 Gemma 3 Multimodal Parameter Count Caveat
Live Hugging Face API verification revealed that `google/gemma-3-4b-it` (`4.300B`), `gemma-3-12b-it` (`12.187B`), and `gemma-3-27b-it` (`27.432B`) include the **~0.417B SigLIP vision encoder** inside `safetensors.total`. Because `llama.cpp` converts the text backbone and vision projector (`mmproj`) into separate GGUF files (verified against `unsloth/gemma-3-*-it-GGUF`: `4B Q8_0 = 4.130 GB` $\Rightarrow 3.88\text{B}$, `12B Q8_0 = 12.510 GB` $\Rightarrow 11.77\text{B}$, `27B Q8_0 = 28.708 GB` $\Rightarrow 27.01\text{B}$), our registry MUST store the **text-only LLM parameter count** (`3.88B`, `11.77B`, `27.01B`) so GGUF size and TPS estimates match actual text-inference GGUFs within <1%.

---

## 4. Empirical `llama-bench` Efficiency (`η_bw`, `η_comp`) & Hybrid `-ngl` Offload Mechanics

### 4.1 Primary-Source `llama-bench` Calibration Dataset
All GPU entries below (except where noted) come directly from the official `ggml-org/llama.cpp` scoreboards on the exact standardized checkpoint `TheBloke/Llama-2-7B-GGUF/llama-2-7b.Q4_0.gguf` (**3,825,807,040 bytes = 3.8258 decimal GB = 3.5631 GiB**, `6.7384B` params, `13.477 GFLOPs/tok` dense prefill; during `tg128` from empty prompt, average KV read is $64 \times 512\text{ KiB} = 0.0336\text{ GB}$, adding +0.88% to `bytes_read`):
* **CUDA Scoreboard:** <https://github.com/ggml-org/llama.cpp/discussions/15013>
* **Vulkan Scoreboard:** <https://github.com/ggml-org/llama.cpp/discussions/10879>
* **AMD ROCm Scoreboard:** <https://github.com/ggml-org/llama.cpp/discussions/15021>
* **Apple Silicon Metal Scoreboard:** <https://github.com/ggml-org/llama.cpp/discussions/4167>
* **Laptop/iGPU CC0 Database:** <https://github.com/AccountDNE/laptop-llm-bench/blob/main/data/results.csv>
* **x86/ARM CPU-only (`-ngl 0` with pure CPU backend / `-nopo 1`) Primary Issue/PR Reports:** `#22525` (<https://github.com/ggml-org/llama.cpp/issues/22525>), `#33343` (<https://github.com/ggml-org/llama.cpp/issues/33343>), `#30991` (<https://github.com/ggml-org/llama.cpp/issues/30991>), `#33664` (<https://github.com/ggml-org/llama.cpp/issues/33664>), `#22250` (<https://github.com/ggml-org/llama.cpp/issues/22250>), `#29397` (<https://github.com/ggml-org/llama.cpp/issues/29397>), `#34640` (`tg128` decode only; `pp512` retracted per `#32368`), `#31229` (<https://github.com/ggml-org/llama.cpp/issues/31229>), `#16000` (<https://github.com/ggml-org/llama.cpp/pull/16000>), `#32147` (<https://github.com/ggml-org/llama.cpp/pull/32147>), `#30069` (<https://github.com/ggml-org/llama.cpp/discussions/30069>).

Hardware theoretical specs verified from NVIDIA Ada/Ampere official specifications (<https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/>), AMD RDNA 3 official specifications (<https://www.amd.com/en/products/graphics/desktops/radeon.html>), and JEDEC DDR4/DDR5/LPDDR5X bus bandwidth formulas (`channels × 8 bytes × MT/s` for DDR; `bus_bits / 8 × MT/s` for LPDDR).

| Backend Class | Hardware & Backend (Model / Test) | Peak Spec BW (GB/s) | Peak FP32 (TFLOPS) | Observed `tg128` (t/s) | Observed `pp512` (t/s) | Effective BW (GB/s) | $\eta_{\text{bw,spec}}$ (w/ KV) | Achieved Prefill (TFLOP/s) | Prefill / FP32 Ratio | Primary Citation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`gpu_discrete`** | NVIDIA RTX 4090 (CUDA FA=1) | 1,008.0 | 82.58 | 188.96 | 14,770.63 | 722.9 | **0.717** (0.723) | 199.06 | **2.41×** | `#15013` |
| **`gpu_discrete`** | NVIDIA RTX 4090 (Vulkan FA=1, coopmat2) | 1,008.0 | 82.58 | 190.10 | 10,830.41 | 727.3 | **0.722** (0.728) | 145.96 | **1.77×** | `#10879` |
| **`gpu_discrete`** | NVIDIA RTX 3090 (CUDA FA=1) | 936.2 | 35.58 | 161.89 | 5,560.06 | 619.4 | **0.662** (0.667) | 74.93 | **2.11×** | `#15013` |
| **`gpu_discrete`** | NVIDIA RTX 4080 (CUDA FA=1) | 716.8 | 48.74 | 143.47 | 9,205.93 | 548.9 | **0.766** (0.772) | 124.07 | **2.55×** | `#15013` |
| **`gpu_discrete`** | NVIDIA RTX 4070 (Vulkan FA=1, coopmat2) | 504.2 | 29.15 | 91.49 | 4,293.57 | 350.0 | **0.694** (0.700) | 57.86 | **1.99×** | `#10879` |
| **`gpu_discrete`** | NVIDIA RTX 3060 12GB (CUDA FA=1) | 360.0 | 12.74 | 76.92 | 2,407.67 | 294.3 | **0.817** (0.825) | 32.45 | **2.55×** | `#15013` |
| **`gpu_discrete`** | NVIDIA RTX 3060 12GB (Vulkan FA=1) | 360.0 | 12.74 | 80.59 | 2,012.88 | 308.3 | **0.856** (0.864) | 27.13 | **2.13×** | `#10879` |
| **`gpu_discrete`** | NVIDIA RTX 4060 Ti 8GB (CUDA FA=1) | 288.0 | 22.06 | 64.03 | 3,803.45 | 245.0 | **0.851** (0.858) | 51.26 | **2.32×** | `#15013` |
| **`gpu_discrete`** | NVIDIA RTX 4060 Laptop (Vulkan FA=1) | 256.0 | 14.60 | 60.01 | 2,358.03 | 229.6 | **0.897** (0.905) | 31.78 | **2.18×** | `#10879` |
| **`gpu_discrete`** | AMD RX 7900 XTX (Vulkan FA=1) | 960.0 | 61.42 | 190.92 | 3,889.54 | 730.4 | **0.761** (0.768) | 52.42 | **0.85×** | `#10879` |
| **`gpu_discrete`** | AMD RX 7900 XTX (ROCm FA=1) | 960.0 | 61.42 | 170.12 | 3,874.25 | 650.8 | **0.678** (0.684) | 52.21 | **0.85×** | `#15021` |
| **`gpu_discrete`** | AMD RX 7800 XT (Vulkan FA=1) | 624.0 | 37.32 | 127.25 | 2,744.55 | 486.8 | **0.780** (0.787) | 36.99 | **0.99×** | `#10879` |
| **`gpu_discrete`** | AMD RX 7800 XT (ROCm FA=0) | 624.0 | 37.32 | 100.94 | 2,151.81 | 386.2 | **0.619** (0.624) | 29.00 | **0.78×** | `#15021` |
| **`gpu_discrete`** | AMD RX 7600 (Vulkan FA=1) | 288.0 | 21.75 | 60.88 | 1,353.47 | 232.9 | **0.809** (0.816) | 18.24 | **0.84×** | `#10879` |
| **`gpu_integrated`** | AMD Ryzen 5 7530U Vega 7 (2×8G DDR4-3200, Win11 Vk FA=1) | 51.2 | 1.79 | 6.17 | 38.23 | 23.6 | **0.461** (0.465) | 0.52 | **0.29×** | `#10879` / `laptop-llm-bench` |
| **`gpu_integrated`** | AMD Ryzen Z1 Extreme 780M (LPDDR5-6400, Vk) | 102.4 | 4.15 | 18.77 | 199.36 | 71.8 | **0.701** (0.707) | 2.69 | **0.65×** | `#10879` |
| **`gpu_integrated`** | Intel Core Ultra 7 258V Arc 140V (LPDDR5X-8533, Vk FA=0) | 136.5 | 4.20 | 24.25 | 667.34 | 92.8 | **0.680** (0.686) | 8.99 | **2.14×** | `#10879` |
| **`gpu_integrated`** | AMD Ryzen AI Max+ 395 8060S (LPDDR5X-8000, Vk FA=1) | 256.0 | 29.70 | 54.38 | 1,704.30 | 208.0 | **0.813** (0.820) | 22.97 | **0.77×** | `#10879` |
| **`gpu_integrated`** | Apple M1 8-core (LPDDR4X, Metal UMA) | 68.3 | 2.60 | 14.15 | 117.96 | 54.1 | **0.793** (0.800) | 1.59 | **0.61×** | `#4167` |
| **`gpu_integrated`** | Apple M2 Max 38-core (LPDDR5, Metal UMA) | 400.0 | 13.60 | 65.95 | 671.31 | 252.3 | **0.631** (0.636) | 9.05 | **0.67×** | `#4167` |
| **`cpu_simd`** | AMD Ryzen 5 5600X (DDR4-3333 2ch, Llama-3.1-8B Q4_K_S 4.69 GB) | 53.3 | 0.84 | 8.67 | — *(retracted; see note)* | 40.7 | **0.763** (0.764) | — | — | `#34640` / `#32368` |
| **`cpu_simd`** | AMD Ryzen 7 5800X (8C Zen 3 AVX2, `ggml_gemm_q4_K_8x8_q8_K`) | — | ~1.20 | — | — | — | — | ~0.84 *(105/core e2e; 135 isolated)* | **~0.70×** (~0.33× `int8_q4_dot`) | `#22525` |
| **`cpu_simd`** | Intel Core i7-13700 (6P AVX2 / AVX-VNNI, Qwen3.5-4B Q4_K_M) | — | ~0.96 | — | 93.2 / 130.6 | — | — | 0.75 / 1.05 | **0.78×** / **1.09×** | `#33343` |
| **`cpu_simd`** | Intel Core i9-12900K (8P/16T AVX2 / AVX-VNNI, Qwen3.8-27B Q3_K_M) | — | ~1.25 | — | 24.81 / 30.91 | — | — | 1.34 / 1.67 | **1.07×** / **1.33×** | `#30991` |
| **`cpu_simd`** | Intel Xeon Silver 4210R (10C AVX-512 VNNI, Qwen3-8B Q4_K_M) | — | ~0.90 | — | 45.7 | — | — | 0.75 | **0.83×** | `#33664` |
| **`cpu_simd`** | AMD Ryzen 5 9600X (6C Zen 5 AVX2 / AVX-512 VNNI, Llama-2-7B Q5_0) | — | 0.98 / 1.97 | — | 78.01 / 125.55 | — | — | 1.05 / 1.69 | **1.07×** / **0.86×** | `#22250` |
| **`cpu_simd`** | AMD Ryzen AI MAX+ 395 (16C Zen 5 AVX-512 / +VNNI+VBMI, Qwen3-4B Q4_K_M) | — | ~4.62 | — | 380.5 / 568.1 | — | — | 3.06 / 4.57 | **0.66×** / **0.99×** (~0.33× `int8_q4_dot`) | `#29397` |
| **`cpu_simd`** | AMD Ryzen 7 7735HS (DDR5-4800 2ch, Qwen3-8B Q4_K_M 5.03 GB) | 76.8 | 1.15 | 10.36 | — | 52.1 | **0.678** (0.679) | — | — | `#31229` |
| **`cpu_simd`** | Raspberry Pi 5 Cortex-A76 (LPDDR4X-4267, Qwen2.5-0.5B Q4_0 0.42 GB) | 17.1 | 0.15 | 33.84 | 289.92 | 14.3 | **0.838** (0.841) | 0.37 | **2.44×** *(ARM dotprod)* | `#30069` |

> **Retraction Note on `#34640` `pp512` (`271.7 t/s`):** Earlier drafts treated `#34640`'s Ryzen 5 5600X `-ngl 0` `pp512` (`271.7 t/s` $\Rightarrow 4.36\text{ TFLOP/s} = 5.19\times$ FP32) as pure CPU prefill. Primary-source inspection shows the reporter used a Windows Vulkan build (`b13171`) on a host with a GTX 1660 SUPER (`265.7 t/s` Vulkan `pp512`) without `-dev none` or `-nopo 1`. Per `ggml-org/llama.cpp#32368`, `-ngl 0` keeps `tg128` (`8.67 t/s`) on CPU, while `op_offload` (`batch >= 32`) silently offloads `pp512` `MUL_MAT` ops to the GPU (`-nopo 1` dropped Qwen3-4B `-ngl 0 pp512` from `1574 -> 55 t/s`), and `4.36 TFLOP/s` exceeds the 5600X's physical `vpmaddubsw` ceiling (`3.38 TOPS`). Therefore `#34640` is retained **strictly for `tg128` decode bandwidth** (`8.67 t/s`), and CPU prefill is calibrated from verified pure-CPU runs (`#22525`, `#33343`, `#30991`, `#33664`, `#22250`, `#29397`; see also `#22525` i7-11700 / Xeon 6443N AVX-512 e2e `pp1024` at `0.58–0.61×` FP32).

### 4.2 Interpreting `η_bw` and `η_comp`: Measured STREAM/FP32 Probe vs Datasheet Peak
Because `which-model-ai` **actively measures** each user's live sustained memory bandwidth (`BW_meas`, via STREAM Triad) and live **FP32 FMA** compute (`F_FP32_meas`, via DX12 FXC SM 5.1 WGSL shader or CPU SIMD), we must carefully distinguish efficiency relative to **datasheet peak** vs efficiency relative to **measured STREAM / FP32 probes**:

1. **Bandwidth Efficiency (`η_bw`):**
   * Real hardware STREAM Triad typically achieves **~82–90%** of datasheet GDDR/HBM peak on discrete GPUs and **~75–85%** of datasheet DDR4/DDR5 peak on CPUs/APUs.
   * Dividing empirical `η_bw,spec` by typical `BW_stream / BW_spec` yields the calibration factor `η_bw,stream` applied directly to `which-model-ai`'s measured `BW_meas`:

| Backend Class | Empirical $\eta_{\text{bw,spec}}$ (vs Datasheet) | Typical STREAM / Spec Ratio | Recommended $\eta_{\text{bw,stream}}$ (vs Measured `BW_meas`) | Practical Notes |
|---|---:|---:|---:|---|
| **`gpu_discrete`** | 0.66–0.90 (median **0.77**) | ~0.85–0.90 | **0.85** (range 0.80–0.90) | Mid-range GPUs (RTX 3060/4060 Ti/RX 7600) sit near 0.90 due to L2/Infinity Cache hiding launch overhead; 1 TB/s flagships (4090/7900 XTX) sit near 0.80–0.85 due to fixed dispatch latency. `Q4_K_M` trims ~3–5% vs `Q4_0`. |
| **`gpu_integrated`** | 0.46–0.81 (RDNA3/Xe2: **0.68–0.81**; Vega/DDR4: **0.46**) | ~0.65–0.82 | **0.75** (modern RDNA3/Xe2/Apple: **0.78**; legacy Vega/Gen11: **0.65**) | iGPU STREAM Triad already captures APU memory-controller & DWM sharing limits! Notice Ryzen 5 7530U (Vega 7, DDR4-3200) is directly representative of Ryzen 5000U-series laptops like Ryzen 3 5300U. |
| **`cpu_simd`** | 0.68–0.76 (dense 8B, dual-ch DDR4/DDR5) | ~0.78–0.85 | **0.80** (range 0.75–0.85) | Assumes `threads = physical P-cores`. **Hybrid Intel CPU warning (`#32147`):** on Alder/Raptor Lake P+E CPUs, spawning threads onto E-cores/SMT drops `tg128` by >50% (`25.89 -> 12.43 t/s`) due to OpenMP barrier stalls. |

2. **Prefill Compute Efficiency (`η_comp`) — Critical Calibration Warning:**
   * Against **native quantized/Tensor/WMMA/INT8 hardware peak**, true Roofline utilization $\eta_{\text{comp,native}}$ obeys $\le 1.0$ across every single architecture:
     * NVIDIA Ada/Ampere CUDA (vs FP16-FP16acc / INT8 Tensor peak): **0.55–0.65**
     * AMD RDNA 3 Vulkan/ROCm (vs FP16 WMMA Matrix peak): **0.42–0.50**
     * Intel Xe2 Arc 140V Vulkan (`KHR_coopmat` vs XMX FP16 peak): **0.27–0.35**
     * Legacy Vega / non-matrix iGPU (vs FP32 vector peak): **0.29–0.35**
     * x86 AVX2 / VNNI / AVX-512 CPU (vs measured L1-resident unpacked `int8_q4_dot` micro-kernel): **0.33–0.45** (recommended **`η_comp,int8 = 0.40`**; accounts for Q4_K nibble/scale unpacking, online Q8_K activation quantization, cache hierarchy traffic, and attention/norm work outside the inner dot-product tile)
   * **HOWEVER**, when multiplying **`F_FP32_meas`** (measured by a portable DX12 FXC SM 5.1 WGSL FP32 FMA shader or CPU FP32 FMA loop!), `which-model-ai` MUST account for the hardware's **FP16/INT8 matrix-unit multiplier** relative to FP32 (`k_comp_vs_fp32 = η_comp,native × M_quant_vs_fp32`):
     * **NVIDIA Turing/Ampere/Ada/Blackwell (`VendorId == 0x10DE`, CUDA/Vk coopmat2):** `k_comp_vs_fp32 ≈ 2.2` (range 1.8–2.5)
     * **AMD RDNA 3/4 Discrete (`VendorId == 0x1002`, dGPU):** `k_comp_vs_fp32 ≈ 0.85` (range 0.78–0.99; note RDNA3 dual-issue FP32 shader probe already measures near-2× single-issue!)
     * **Intel Arc / Lunar Lake Xe2 (`VendorId == 0x8086`, XMX `KHR_coopmat`):** `k_comp_vs_fp32 ≈ 2.1`
     * **Modern AMD RDNA 3 / Apple UMA iGPU:** `k_comp_vs_fp32 ≈ 0.65`
     * **Legacy Vega / Polaris / Intel Gen11 / Pascal (no matrix cores):** `k_comp_vs_fp32 ≈ 0.30`
     * **x86-64 CPU (`cpu_simd`):** **Primary** calibration directly uses measured L1-resident INT8 Q4 dot-product throughput with **`η_comp,int8 = 0.40`** (range `0.33–0.45`, verified across AVX2 `#22525` and AVX-512 VNNI `#29397`). **Fallback** (used ONLY when direct INT8 measurement is absent or non-positive): **`k_comp_vs_fp32 = 0.85`** (verified pure-CPU range `0.65–1.10`, spanning AVX2 non-VNNI `~0.70–1.07×` and AVX-VNNI/AVX-512 VNNI `~0.83–1.33×`). Never inflate non-VNNI CPUs above their physical INT8 dot-product ceiling!

---

### 4.3 Mathematical Model of `llama.cpp` `-ngl` Hybrid GPU+CPU Offload vs WDDM Shared-Memory Spill
Verified directly from `ggml-org/llama.cpp` `src/llama-model.cpp` lines 1954–1975 (<https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model.cpp>):

```cpp
const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);
const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_all + 1);
// Layers 0 .. i_gpu_start - 1 -> CPU backend (System RAM)
// Layers i_gpu_start .. n_layer_all - 1 -> GPU backend (VRAM)
// Output head (layer index n_layer_all) -> GPU if n_gpu_layers >= 1 (counts as 1 layer)
// Token embedding lookup (dev_input) -> ALWAYS stays on CPU (negligible O(1) row lookup)
```

This source code proves **two fundamentally different physical regimes** on Windows discrete-GPU systems:

#### Regime A: Explicit Partial Offload (`-ngl k` where $0 < k < L + 1$, fitting cleanly inside physical VRAM)
* **What actually happens:** `llama.cpp` places layers $0 \dots (L - k)$ and their KV cache slices in System RAM and **executes them on the CPU**; it places the remaining $k$ layers (including `output.weight`) and their KV cache slices in VRAM and **executes them on the GPU**.
* **PCIe traffic is NOT weight streaming:** During autoregressive decode ($B=1$), the weights NEVER cross PCIe! Only the single-token hidden-state activation vector ($1 \times d_{\text{model}} \times 4\text{ bytes} = 16\text{–}32\text{ KiB}$) crosses PCIe once at the single boundary layer `i_gpu_start`, plus the final logits/token ID back to CPU (total $< 100\text{ KiB/token}$, taking $< 0.05\text{ ms}$ over PCIe Gen3/4, including synchronization fence latency $T_{\text{sync}} \approx 0.15\text{–}0.40\text{ ms}$).
* **Exact Serial Harmonic-Mean Latency Equation:** Let $\alpha = \frac{k}{L + 1} \in [0, 1]$ be the GPU-offloaded weight/KV fraction, and $M_{\text{read}} = M_{\text{active\_weights}} + M_{\text{KV\_read}}(S)$:
  $$T_{\text{tok}}(\alpha) = \frac{\alpha \cdot M_{\text{read}}}{\eta_{\text{bw,gpu}} \cdot \text{BW}_{\text{vram}}} + \frac{(1 - \alpha) \cdot M_{\text{read}}}{\eta_{\text{bw,cpu}} \cdot \text{BW}_{\text{ram}}} + T_{\text{sync}}$$
  $$\text{TPS}_{\text{hybrid}}(\alpha) = \frac{1}{T_{\text{tok}}(\alpha)} = \frac{1}{M_{\text{read}} \left(\frac{\alpha}{\text{BW}_{\text{eff,gpu}}} + \frac{1 - \alpha}{\text{BW}_{\text{eff,cpu}}}\right) + T_{\text{sync}}}$$
* **Amdahl's Law Consequence (Non-Linear Cliff!):** Effective aggregate bandwidth is the **weighted harmonic mean**, NOT linear interpolation:
  * Example: RTX 4090 ($\text{BW}_{\text{eff,gpu}} \approx 750\text{ GB/s}$) + dual-channel DDR5 ($\text{BW}_{\text{eff,cpu}} \approx 60\text{ GB/s}$) running a 16 GB model:
    * $\alpha = 1.00$ (100% VRAM): **46.9 tok/s**
    * $\alpha = 0.80$ (80% VRAM, 20% CPU): $\frac{1}{16 \times (0.8/750 + 0.2/60)} \approx \mathbf{14.2\text{ tok/s}}$ (only 30% of GPU speed despite 80% offload!)
    * $\alpha = 0.50$ (50% VRAM, 50% CPU): $\mathbf{6.9\text{ tok/s}}$ (barely 1.85× CPU-only speed of 3.75 tok/s!)
* **MoE Offload Corollary (`--n-cpu-moe` / `-ot exps=CPU`):** On sparse MoE models like `Qwen3-30B-A3B` (30.5B total, 3.3B active), keeping dense attention + KV cache + shared tensors on GPU and offloading routed experts to System RAM means the CPU only reads $3.3\text{B} \times 4.86 / 8 \approx 2.0\text{ GB/token}$ at DDR5 bandwidth (achieving 25–38 tok/s — verified in PR `#34600` on i7-13650HX + RTX 4060 Laptop: `35–39 tok/s`!).
* **UMA / iGPU Corollary:** On integrated APUs (e.g., Ryzen 3 5300U, Radeon 780M, Lunar Lake), GPU VRAM and System RAM share the **same physical DRAM controller** ($\text{BW}_{\text{vram}} \equiv \text{BW}_{\text{ram}}$). Splitting layers across iGPU and CPU adds synchronization overhead without increasing memory bandwidth; models should run either fully on iGPU (`-ngl 99`, if within DXGI `LOCAL.Budget`) or fully on CPU (`-ngl 0`). *(Also note `llama.cpp` Issue `#31229`: on Qwen3 with `-ngl 0` in Vulkan/CUDA builds, small per-head RMSNorm ops can trigger unintended GPU splits unless `-dev none` or `GGML_OP_OFFLOAD_MIN_BATCH=64` is used.)*

#### Regime B: Windows WDDM Shared-GPU-Memory Spill (Catastrophic PCIe Thrashing)
* **What happens when `-ngl` exceeds physical VRAM (`DXGI` `LOCAL.Budget`) on Windows:**
  Instead of failing cleanly with OOM, Windows WDDM virtualizes GPU allocations by silently migrating overflow tensor pages into **Shared GPU Memory** (host system RAM mapped over PCIe).
* **Mathematical Penalty:** Every token, the **GPU itself** stalls waiting to stream spilled weight fraction $\alpha_{\text{spill}}$ across the PCIe bus (real unidirectional H2D throughput: ~11–12 GB/s on PCIe 3.0 x16, ~22–26 GB/s on PCIe 4.0 x16, ~11–13 GB/s on PCIe 4.0 x8 like RTX 4060!) PLUS WDDM DMA/page-fault latency:
  $$T_{\text{tok,spill}} \ge \frac{\alpha_{\text{local}} M_{\text{read}}}{\text{BW}_{\text{eff,gpu}}} + \frac{\alpha_{\text{spill}} M_{\text{read}}}{\eta_{\text{pcie}} \cdot \text{BW}_{\text{pcie}}} + T_{\text{wddm\_fault}}$$
  where $\eta_{\text{pcie}} \approx 0.50\text{–}0.75$ under fine-grained kernel reads (yielding effective spill bandwidth of only **6–18 GB/s** — **3×–6× slower than explicit CPU RAM execution**!).
* **Recommendation for `which-model-ai`:**
  1. Compute exact safe `max_ngl` strictly from **physical local VRAM budget** (`DXGI_MEMORY_SEGMENT_GROUP_LOCAL.Budget` minus `M_overhead` and `M_KV`), **never** counting WDDM `SharedSystemMemory` / `NON_LOCAL` as VRAM on discrete GPUs.
  2. When a model exceeds local VRAM (`0 < max_ngl < L + 1`), classify it as **`Hybrid (CPU+GPU)`**, compute its predicted speed via the **Regime A harmonic-mean formula**, and print the exact recommended `-ngl <k>` flag so the user avoids WDDM shared-memory spill!
  3. On Windows laptops with **asymmetric Flex-Mode RAM** (such as 8 GiB + 4 GiB DDR4-3200), note that allocations spilling beyond the dual-channel window ($2 \times \min(\text{DIMM}_A, \text{DIMM}_B) = 8\text{ GiB}$) drop from dual-channel (~51.2 GB/s) to single-channel (~25.6 GB/s) bandwidth.

---

## 5. Summary of Key Discrepancies vs Naive Assumptions

1. **`Q4_K_M` is 4.87 bpw (not 4.50), `Q3_K_M` is 3.96 bpw (not 3.44):** Caused by `llama-quant.cpp` mixed-precision tensor promotions (`output.weight`, tied embeddings, ~50% of `attn_v`/`ffn_down`).
2. **Explicit `head_dim` overrides `hidden_size / num_attention_heads`:** Critical on Qwen3-4B/32B/30B-A3B, Mistral-Small-24B, Gemma 2 (2B/9B), and Gemma 3 (4B/12B).
3. **SWA (Gemma 2/3) & MLA (DeepSeek-V2-Lite) reduce KV cache by 2.7×–7.1×:** Modeling them as standard full GQA massively over-reports VRAM usage at $\ge 4\text{k}$ context.
4. **Gemma 3 HF `safetensors.total` includes a ~0.42B vision tower:** Text-only GGUFs are `3.88B / 11.77B / 27.01B`, not `4.30B / 12.19B / 27.43B`.
5. **Prefill speed vs FP32 FMA probe exceeds 1.0× on Tensor Core / XMX GPUs, but NOT on non-VNNI x86 CPUs:** Because DX12 FXC WGSL probes FP32 FMA while `llama.cpp` executes quantized FP16/INT8 GEMM on GPU matrix units, `k_comp_vs_fp32` is ~2.2× on NVIDIA, ~2.1× on Intel Xe2, ~0.85× on AMD RDNA3 dGPU, and ~0.30× on legacy Vega iGPU. On x86-64 CPUs, pure-CPU prefill (avoiding `#34640`/`#32368` silent GPU `op_offload`) is calibrated primarily against directly measured L1 `int8_q4_dot` throughput at **`η_comp,int8 = 0.40`** (range `0.33–0.45`), falling back to **`k_comp_vs_fp32 = 0.85`** (range `0.65–1.10×`) only when direct INT8 is unavailable.
6. **Hybrid `-ngl` follows the harmonic mean (Amdahl's Law), not linear interpolation:** Offloading 80% of layers to a fast GPU yields ~30% of full GPU speed — while letting WDDM spill into Shared GPU Memory drops performance far below CPU-only execution.

---

## 6. Master Bibliography (Direct Primary URLs)

1. McCalpin, J. D. (1995). *Memory Bandwidth and Machine Balance in Current High Performance Computers*. IEEE TCCA Newsletter, pp. 19–25. <https://www.cs.virginia.edu/stream/ref.html> | Source (`stream.c` v5.10): <https://www.cs.virginia.edu/stream/FTP/Code/stream.c>
2. Williams, S., Waterman, A., & Patterson, D. (2009). *Roofline: An Insightful Visual Performance Model for Multicore Architectures*. Communications of the ACM, 52(4), 65–76. <https://doi.org/10.1145/1498765.1498785>
3. Pope, R., Douglas, S., Chowdhery, A., Devlin, J., Bradbury, J., Levskaya, A., Heek, J., Xiao, K., Agrawal, S., & Dean, J. (2023). *Efficiently Scaling Transformer Inference*. MLSys 2023 / arXiv:2211.05102. <https://arxiv.org/abs/2211.05102>
4. Yuan, Z., Shang, Y., Zhou, Y., Dong, Z., Zhou, Z., Xue, C., Wu, B., Li, Z., Gu, Q., Lee, Y. J., Yan, Y., Chen, B., Sun, G., & Keutzer, K. (2024). *LLM Inference Unveiled: Survey and Roofline Model Insights*. arXiv:2402.16363. <https://arxiv.org/abs/2402.16363> | Tool: <https://github.com/hahnyuan/LLM-Viewer>
5. MLCommons Inference Working Group. *MLPerf Inference Rules (`inference_rules.adoc`)*. <https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc>
6. Brysbaert, M. (2019). *How many words do we read per minute? A review and meta-analysis of reading rate*. Journal of Memory and Language, 109, 104047. <https://doi.org/10.1016/j.jml.2019.104047>
7. Jiang, A. Q., et al. (2024). *Mixtral of Experts*. arXiv:2401.04088. <https://arxiv.org/abs/2401.04088>
8. DeepSeek-AI (2024). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. arXiv:2405.04434. <https://arxiv.org/abs/2405.04434>
9. Gemma Team, Google DeepMind (2025). *Gemma 3 Technical Report*. arXiv:2503.19786. <https://arxiv.org/abs/2503.19786>
10. `ggml-org/llama.cpp` Primary Source Files:
    * Block quantization structs: <https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h>
    * Type traits table: <https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml.c>
    * Mixed-quantization tensor selection: <https://github.com/ggml-org/llama.cpp/blob/master/src/llama-quant.cpp>
    * Layer offloading (`-ngl` / `i_gpu_start`): <https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model.cpp>
    * Compute buffer reservation: <https://github.com/ggml-org/llama.cpp/blob/master/src/llama-context.cpp>
    * `--fit-target` 1024 MiB default: <https://github.com/ggml-org/llama.cpp/blob/master/common/common.h>
11. `ggml-org/llama.cpp` Empirical `llama-bench` Scoreboards & Reports:
    * NVIDIA CUDA (`#15013`): <https://github.com/ggml-org/llama.cpp/discussions/15013>
    * Vulkan (`#10879`): <https://github.com/ggml-org/llama.cpp/discussions/10879>
    * AMD ROCm (`#15021`): <https://github.com/ggml-org/llama.cpp/discussions/15021>
    * Apple Silicon (`#4167`): <https://github.com/ggml-org/llama.cpp/discussions/4167>
    * ARM CPUs (`#30069`): <https://github.com/ggml-org/llama.cpp/discussions/30069>
    * Laptop/iGPU CC0 Database: <https://github.com/AccountDNE/laptop-llm-bench/blob/main/data/results.csv>
    * x86 CPU-only & Hybrid Reports: `#22525`, `#22250`, `#29397`, `#30991`, `#33343`, `#33664`, `#32368` (GPU `op_offload` with `-ngl 0`), `#34640` (`tg128` decode only; `pp512` retracted per `#32368`), `#31229`, `#32147`, `#16000`, `#34600` under <https://github.com/ggml-org/llama.cpp>
