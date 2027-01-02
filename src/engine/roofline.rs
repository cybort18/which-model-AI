//! Roofline LLM performance model: exact memory footprints, KV cache architectures,
//! decode throughput (Dense/MoE across VRAM/UMA/CPU/Hybrid `-ngl`), WDDM spill detection,
//! and compute-vs-memory Roofline TTFT.
//!
//! # Primary Sources (`docs/research_models_and_math.md`)
//! - Williams, Waterman, & Patterson (2009), *Roofline Model*, CACM 52(4)
//! - Pope et al. (2023), *Efficiently Scaling Transformer Inference*, MLSys / arXiv:2211.05102
//! - Yuan et al. (2024), *LLM Inference Unveiled*, arXiv:2402.16363
//! - `llama.cpp` internals (`src/llama-model.cpp`, `src/llama-context.cpp`, `common/common.h`,
//!   `src/llama-kv-cache-iswa.cpp`) and empirical `llama-bench` measurements.

use crate::engine::quant::{KvCacheDtype, PARAMS_PER_BILLION, QuantFormat, f64_to_u64_bytes};
use crate::platform::{
    CpuBenchmarkResult, DECIMAL_GIGA, GpuAdapterInfo, GpuBenchmarkResult, GpuComputeClass,
    GpuMemoryArchitecture,
};
use serde::{Deserialize, Serialize};

/// Exact binary KiB in bytes (`1024`).
pub const BYTES_PER_KIB: f64 = 1_024.0;
/// Exact binary MiB in bytes (`1024^2`).
pub const BYTES_PER_MIB: f64 = 1_048_576.0;
/// Exact binary GiB in bytes (`1024^3`).
pub const BYTES_PER_GIB: f64 = 1_073_741_824.0;
/// Exact decimal GB in bytes (`10^9`).
pub const BYTES_PER_DECIMAL_GB: f64 = DECIMAL_GIGA;

/// Canonical abstract GQA FP16 KV cache coefficient (`40.5 * sqrt(P_B)` KiB/tok), originally
/// fitted across 18 dense GQA models (1.2B-72.7B, log-log `R^2 = 0.756`); across the current 48
/// dense `standard_gqa` registry models (0.135B-72.706B): log-log `R^2 = 0.545`, MAPE = `42.8%`,
/// `actual / pred` spread `0.322x-3.624x` (excludes SWA/MLA). Per-model evaluations always use
/// exact `config.json` KV geometry.
pub const CANONICAL_GQA_KV_FP16_KIB_PER_TOK_SQRT_PB: f64 = 40.5;

/// Minimum allowed prefill saturation / efficiency factor `tau`.
pub const TAU_MIN: f64 = 0.25;
/// Maximum allowed prefill saturation / efficiency factor `tau`.
pub const TAU_MAX: f64 = 1.0;

/// Execution backend class governing runtime memory overhead and calibration factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendKind {
    /// Discrete GPU with physically separate local VRAM.
    DiscreteGpu,
    /// Integrated GPU / APU with unified shared memory (`UMA`).
    UnifiedUmaGpu,
    /// Host CPU executing directly from System RAM.
    CpuOnly,
}

impl From<GpuMemoryArchitecture> for BackendKind {
    fn from(arch: GpuMemoryArchitecture) -> Self {
        match arch {
            GpuMemoryArchitecture::Discrete => Self::DiscreteGpu,
            GpuMemoryArchitecture::UnifiedUma => Self::UnifiedUmaGpu,
        }
    }
}

/// Linearly scaled, clamped runtime memory reserve (`M_overhead`) in **GiB**, matching
/// `llama.cpp` `sched_reserve` compute scratchpad + driver context + `--fit-target` (`1024 MiB`).
///
/// Formula (`docs/research_models_and_math.md` §2.3):
/// `M_overhead(GiB) = clamp(base_gib + per_billion_gib * P_B, min_gib, max_gib)`
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OverheadProfile {
    pub base_gib: f64,
    pub per_billion_gib: f64,
    pub min_gib: f64,
    pub max_gib: f64,
}

impl Default for OverheadProfile {
    fn default() -> Self {
        Self::DISCRETE_GPU
    }
}

impl OverheadProfile {
    /// Verified discrete GPU overhead: `clamp(0.85 + 0.015 * P_B, 0.90, 1.60)` GiB.
    pub const DISCRETE_GPU: Self = Self {
        base_gib: 0.85,
        per_billion_gib: 0.015,
        min_gib: 0.90,
        max_gib: 1.60,
    };

    /// Verified integrated/UMA GPU overhead: `clamp(0.65 + 0.012 * P_B, 0.65, 1.60)` GiB.
    pub const UNIFIED_UMA_GPU: Self = Self {
        base_gib: 0.65,
        per_billion_gib: 0.012,
        min_gib: 0.65,
        max_gib: 1.60,
    };

    /// Verified CPU-only System RAM overhead: `clamp(0.45 + 0.010 * P_B, 0.45, 1.60)` GiB.
    pub const CPU_ONLY: Self = Self {
        base_gib: 0.45,
        per_billion_gib: 0.010,
        min_gib: 0.45,
        max_gib: 1.60,
    };

    /// Returns a sanitized copy with finite non-negative bounds (`min_gib <= max_gib`).
    #[must_use]
    pub fn sanitized(self) -> Self {
        let base_gib = sanitize_non_neg(self.base_gib);
        let per_billion_gib = sanitize_non_neg(self.per_billion_gib);
        let min_gib = sanitize_non_neg(self.min_gib);
        let max_gib = sanitize_non_neg(self.max_gib).max(min_gib);
        Self {
            base_gib,
            per_billion_gib,
            min_gib,
            max_gib,
        }
    }

    /// Evaluates runtime memory overhead in floating-point **bytes** for `total_params_b`.
    #[must_use]
    pub fn overhead_bytes_f64(self, total_params_b: f64) -> f64 {
        let s = self.sanitized();
        let p = sanitize_non_neg(total_params_b);
        let gib = (s.base_gib + s.per_billion_gib * p).clamp(s.min_gib, s.max_gib);
        gib * BYTES_PER_GIB
    }

    /// Evaluates runtime memory overhead in exact `u64` **bytes**.
    #[must_use]
    pub fn overhead_bytes(self, total_params_b: f64) -> u64 {
        f64_to_u64_bytes(self.overhead_bytes_f64(total_params_b))
    }
}

/// Configurable empirical Roofline calibration coefficients grounded in primary `llama-bench`
/// runs (`docs/research_models_and_math.md` §2.3, §4.2, §4.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CalibrationConfig {
    // --- Decode bandwidth efficiency `eta_bw` relative to measured STREAM Triad (`BW_meas`) ---
    /// Discrete GPU decode bandwidth utilization vs measured VRAM STREAM Triad (`0.85`).
    pub eta_bw_gpu_discrete: f64,
    /// Modern UMA iGPU (RDNA 3 / Xe2 / Apple Silicon) decode utilization vs STREAM (`0.78`).
    pub eta_bw_gpu_integrated_modern: f64,
    /// Default integrated GPU decode utilization vs STREAM (`0.75`).
    pub eta_bw_gpu_integrated_default: f64,
    /// Legacy non-matrix iGPU (AMD Vega / Intel Gen11 DDR4) decode utilization vs STREAM (`0.65`).
    pub eta_bw_gpu_integrated_legacy: f64,
    /// Host CPU SIMD (physical P-cores) decode utilization vs RAM STREAM Triad (`0.80`).
    pub eta_bw_cpu_simd: f64,

    // --- Prefill compute multiplier `k_comp_vs_fp32` relative to measured FP32 FMA ---
    /// NVIDIA Tensor Core (`CUDA` / Vulkan `coopmat2`) prefill multiplier vs FP32 FMA (`2.2`).
    pub k_comp_nvidia_tensor: f64,
    /// AMD RDNA 3/4 discrete GPU prefill multiplier vs FP32 FMA (`0.85`).
    pub k_comp_amd_rdna_discrete: f64,
    /// Intel Arc / Lunar Lake Xe2 XMX prefill multiplier vs FP32 FMA (`2.1`).
    pub k_comp_intel_xmx: f64,
    /// Modern UMA iGPU (RDNA 3 780M / Apple Silicon) prefill multiplier vs FP32 FMA (`0.65`).
    pub k_comp_modern_uma_igpu: f64,
    /// Legacy non-matrix GPU/iGPU (Vega / Polaris / Iris Xe-LP / Pascal) multiplier vs FP32 (`0.30`).
    pub k_comp_legacy_non_matrix: f64,
    /// Conservative fallback for unrecognized discrete GPUs (`0.85`).
    pub k_comp_generic_discrete: f64,
    /// Conservative fallback for unrecognized integrated GPUs (`0.50`).
    pub k_comp_generic_integrated: f64,
    /// Fallback x86-64 CPU quantized prefill multiplier vs measured FP32 FMA (`0.85`, verified
    /// pure-CPU range `0.65–1.10`) used ONLY when direct INT8 dot-product measurement is absent.
    pub k_comp_cpu_vs_fp32: f64,
    /// Primary Roofline utilization applied to directly measured L1-resident CPU Q4/INT8
    /// dot-product throughput (`0.40`, verified pure-CPU range `0.33–0.45`).
    pub eta_comp_cpu_int8: f64,

    // --- Prefill micro-batch & `tau` saturation ---
    /// `llama.cpp` micro-batch size (`n_ubatch = 512`), calibration saturation point for `tau`.
    pub prefill_ubatch_tokens: u32,
    /// Optional explicit override for prefill efficiency `tau` (always clamped to `[0.25, 1.0]`).
    pub tau_override: Option<f64>,

    // --- Hybrid `-ngl` layer split & Windows WDDM spill modeling ---
    /// Per-token boundary activation transfer + GPU/CPU fence sync latency in milliseconds (`0.25 ms`).
    pub hybrid_sync_latency_ms: f64,
    /// Effective PCIe utilization during fine-grained WDDM shared-VRAM spill reads (`0.60`, mid of 0.50–0.75).
    pub wddm_pcie_spill_efficiency: f64,
    /// Conservative per-token WDDM DMA/page-fault latency penalty in milliseconds when spilling (`2.0 ms`).
    pub wddm_page_fault_latency_ms: f64,
    /// Fallback unidirectional PCIe bandwidth in **decimal GB/s** if PCIe H2D/D2H was not measured (`12.5 GB/s`).
    pub default_pcie_gb_s: f64,
    /// Optional per-token decode kernel-launch / framework overhead floor in **milliseconds**.
    /// Defaults to `0.0` (no uncalibrated magic constant assumed); configurable via `--calibration`.
    pub decode_launch_overhead_ms: f64,

    // --- Runtime memory reserve (`M_overhead`) ---
    pub overhead_dgpu: OverheadProfile,
    pub overhead_igpu_uma: OverheadProfile,
    pub overhead_cpu: OverheadProfile,
}

impl Default for CalibrationConfig {
    fn default() -> Self {
        Self {
            eta_bw_gpu_discrete: 0.85,
            eta_bw_gpu_integrated_modern: 0.78,
            eta_bw_gpu_integrated_default: 0.75,
            eta_bw_gpu_integrated_legacy: 0.65,
            eta_bw_cpu_simd: 0.80,
            k_comp_nvidia_tensor: 2.2,
            k_comp_amd_rdna_discrete: 0.85,
            k_comp_intel_xmx: 2.1,
            k_comp_modern_uma_igpu: 0.65,
            k_comp_legacy_non_matrix: 0.30,
            k_comp_generic_discrete: 0.85,
            k_comp_generic_integrated: 0.50,
            k_comp_cpu_vs_fp32: 0.85,
            eta_comp_cpu_int8: 0.40,
            prefill_ubatch_tokens: 512,
            tau_override: None,
            hybrid_sync_latency_ms: 0.25,
            wddm_pcie_spill_efficiency: 0.60,
            wddm_page_fault_latency_ms: 2.0,
            default_pcie_gb_s: 12.5,
            decode_launch_overhead_ms: 0.0,
            overhead_dgpu: OverheadProfile::DISCRETE_GPU,
            overhead_igpu_uma: OverheadProfile::UNIFIED_UMA_GPU,
            overhead_cpu: OverheadProfile::CPU_ONLY,
        }
    }
}

impl CalibrationConfig {
    /// Returns the verified decode bandwidth efficiency `eta_bw` (vs measured STREAM Triad)
    /// for a GPU adapter's memory architecture and compute class.
    #[must_use]
    pub fn eta_bw_for_gpu(
        &self,
        memory_arch: GpuMemoryArchitecture,
        compute_class: GpuComputeClass,
    ) -> f64 {
        let raw = match memory_arch {
            GpuMemoryArchitecture::Discrete => self.eta_bw_gpu_discrete,
            GpuMemoryArchitecture::UnifiedUma => match compute_class {
                GpuComputeClass::ModernUmaIgpu | GpuComputeClass::IntelXmx => {
                    self.eta_bw_gpu_integrated_modern
                }
                GpuComputeClass::LegacyNonMatrix => self.eta_bw_gpu_integrated_legacy,
                _ => self.eta_bw_gpu_integrated_default,
            },
        };
        sanitize_unit_positive(raw)
    }

    /// Returns the verified CPU decode bandwidth efficiency `eta_bw` (vs measured RAM STREAM Triad).
    #[must_use]
    pub fn eta_bw_for_cpu(&self) -> f64 {
        sanitize_unit_positive(self.eta_bw_cpu_simd)
    }

    /// Returns the verified prefill compute factor `k_comp_vs_fp32` for a GPU compute class.
    #[must_use]
    pub fn k_comp_for_gpu(&self, compute_class: GpuComputeClass) -> f64 {
        let raw = match compute_class {
            GpuComputeClass::NvidiaTensor => self.k_comp_nvidia_tensor,
            GpuComputeClass::AmdRdnaDiscrete => self.k_comp_amd_rdna_discrete,
            GpuComputeClass::IntelXmx => self.k_comp_intel_xmx,
            GpuComputeClass::ModernUmaIgpu => self.k_comp_modern_uma_igpu,
            GpuComputeClass::LegacyNonMatrix => self.k_comp_legacy_non_matrix,
            GpuComputeClass::GenericDiscrete => self.k_comp_generic_discrete,
            GpuComputeClass::GenericIntegrated => self.k_comp_generic_integrated,
        };
        sanitize_non_neg(raw)
    }

    /// Returns the verified CPU prefill compute multiplier vs measured FP32 FMA.
    #[must_use]
    pub fn k_comp_for_cpu_fp32(&self) -> f64 {
        sanitize_non_neg(self.k_comp_cpu_vs_fp32)
    }

    /// Returns native Roofline utilization for directly measured CPU INT8 dot-product throughput.
    #[must_use]
    pub fn eta_comp_for_cpu_int8(&self) -> f64 {
        sanitize_unit_positive(self.eta_comp_cpu_int8)
    }

    /// Returns the [`OverheadProfile`] matching `backend`.
    #[must_use]
    pub fn overhead_profile_for(&self, backend: BackendKind) -> OverheadProfile {
        match backend {
            BackendKind::DiscreteGpu => self.overhead_dgpu.sanitized(),
            BackendKind::UnifiedUmaGpu => self.overhead_igpu_uma.sanitized(),
            BackendKind::CpuOnly => self.overhead_cpu.sanitized(),
        }
    }

    /// Returns hybrid boundary synchronization latency in **seconds**.
    #[must_use]
    pub fn hybrid_sync_latency_seconds(&self) -> f64 {
        sanitize_non_neg(self.hybrid_sync_latency_ms) / 1_000.0
    }

    /// Returns WDDM page-fault latency penalty in **seconds**.
    #[must_use]
    pub fn wddm_page_fault_latency_seconds(&self) -> f64 {
        sanitize_non_neg(self.wddm_page_fault_latency_ms) / 1_000.0
    }

    /// Returns optional per-token decode launch overhead floor in **seconds**.
    #[must_use]
    pub fn decode_launch_overhead_seconds(&self) -> f64 {
        sanitize_non_neg(self.decode_launch_overhead_ms) / 1_000.0
    }

    /// Validates all fields of a user-supplied [`CalibrationConfig`] (rejecting NaN/Inf, out-of-range
    /// efficiencies, negative latencies, or inverted overhead bounds).
    pub fn validate(&self) -> Result<(), String> {
        let unit_fields = [
            ("eta_bw_gpu_discrete", self.eta_bw_gpu_discrete),
            (
                "eta_bw_gpu_integrated_modern",
                self.eta_bw_gpu_integrated_modern,
            ),
            (
                "eta_bw_gpu_integrated_default",
                self.eta_bw_gpu_integrated_default,
            ),
            (
                "eta_bw_gpu_integrated_legacy",
                self.eta_bw_gpu_integrated_legacy,
            ),
            ("eta_bw_cpu_simd", self.eta_bw_cpu_simd),
            ("eta_comp_cpu_int8", self.eta_comp_cpu_int8),
            (
                "wddm_pcie_spill_efficiency",
                self.wddm_pcie_spill_efficiency,
            ),
        ];
        for (name, val) in unit_fields {
            if !val.is_finite() || val <= 0.0 || val > 1.0 {
                return Err(format!(
                    "calibration field `{name}` must be finite in (0.0, 1.0], got {val}"
                ));
            }
        }

        let non_neg_fields = [
            ("k_comp_nvidia_tensor", self.k_comp_nvidia_tensor),
            ("k_comp_amd_rdna_discrete", self.k_comp_amd_rdna_discrete),
            ("k_comp_intel_xmx", self.k_comp_intel_xmx),
            ("k_comp_modern_uma_igpu", self.k_comp_modern_uma_igpu),
            ("k_comp_legacy_non_matrix", self.k_comp_legacy_non_matrix),
            ("k_comp_generic_discrete", self.k_comp_generic_discrete),
            ("k_comp_generic_integrated", self.k_comp_generic_integrated),
            ("k_comp_cpu_vs_fp32", self.k_comp_cpu_vs_fp32),
            ("hybrid_sync_latency_ms", self.hybrid_sync_latency_ms),
            (
                "wddm_page_fault_latency_ms",
                self.wddm_page_fault_latency_ms,
            ),
            ("default_pcie_gb_s", self.default_pcie_gb_s),
            ("decode_launch_overhead_ms", self.decode_launch_overhead_ms),
        ];
        for (name, val) in non_neg_fields {
            if !val.is_finite() || val < 0.0 {
                return Err(format!(
                    "calibration field `{name}` must be finite and >= 0.0, got {val}"
                ));
            }
        }

        if let Some(tau) = self.tau_override
            && (!tau.is_finite() || !(TAU_MIN..=TAU_MAX).contains(&tau))
        {
            return Err(format!(
                "calibration field `tau_override` must be finite in [{TAU_MIN}, {TAU_MAX}], got {tau}"
            ));
        }

        for (label, prof) in [
            ("overhead_dgpu", self.overhead_dgpu),
            ("overhead_igpu_uma", self.overhead_igpu_uma),
            ("overhead_cpu", self.overhead_cpu),
        ] {
            for (sub, val) in [
                ("base_gib", prof.base_gib),
                ("per_billion_gib", prof.per_billion_gib),
                ("min_gib", prof.min_gib),
                ("max_gib", prof.max_gib),
            ] {
                if !val.is_finite() || val < 0.0 {
                    return Err(format!(
                        "calibration field `{label}.{sub}` must be finite and >= 0.0, got {val}"
                    ));
                }
            }
            if prof.min_gib > prof.max_gib {
                return Err(format!(
                    "calibration field `{label}` has min_gib ({}) > max_gib ({})",
                    prof.min_gib, prof.max_gib
                ));
            }
        }

        Ok(())
    }

    /// Parses a partial or full JSON calibration override (UTF-8 BOM safe) and validates all fields.
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let stripped = raw.strip_prefix('\u{feff}').unwrap_or(raw);
        let cfg: Self =
            serde_json::from_str(stripped).map_err(|e| format!("invalid calibration JSON: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Reads and validates a partial or full JSON calibration override file from disk.
    pub fn from_json_file(path: &std::path::Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read calibration file '{}': {e}", path.display()))?;
        Self::from_json_str(&raw)
    }
}

/// Clamps any prefill saturation / efficiency factor `tau` strictly into `[0.25, 1.0]`.
/// Non-finite values fall back safely to [`TAU_MIN`] (`0.25`).
#[must_use]
pub fn clamp_tau(raw_tau: f64) -> f64 {
    if !raw_tau.is_finite() {
        return TAU_MIN;
    }
    raw_tau.clamp(TAU_MIN, TAU_MAX)
}

/// Computes prompt-length GEMM saturation factor `tau = clamp(prompt_tokens / ubatch_tokens, 0.25, 1.0)`.
///
/// Calibrated so `prompt_tokens >= 512` (`llama-bench pp512` and LPR v1.0 `1024`-token prompt)
/// evaluates at `tau = 1.0`, while short prompts reflect tensor/SIMD tile under-utilization
/// without dropping below `0.25`.
#[must_use]
pub fn prefill_saturation_tau(prompt_tokens: u32, ubatch_tokens: u32) -> f64 {
    if ubatch_tokens == 0 {
        return TAU_MAX;
    }
    clamp_tau((prompt_tokens as f64) / (ubatch_tokens as f64))
}

/// Resolves effective prefill `tau` in `[0.25, 1.0]`, applying `tau_override` if configured or
/// prompt saturation combined with optional thermal stability derating.
#[must_use]
pub fn resolve_prefill_tau(
    prompt_tokens: u32,
    thermal_stability_ratio: Option<f64>,
    config: &CalibrationConfig,
) -> f64 {
    if let Some(override_tau) = config.tau_override {
        return clamp_tau(override_tau);
    }
    let base_tau = prefill_saturation_tau(prompt_tokens, config.prefill_ubatch_tokens);
    let thermal = thermal_stability_ratio
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.min(1.0))
        .unwrap_or(1.0);
    clamp_tau(base_tau * thermal)
}

/// Number of prefill weight-read micro-batch passes (`1.0` when `ubatch_tokens == 0`, matching
/// [`prefill_saturation_tau`]'s unbounded single-batch semantics).
#[inline]
pub(crate) fn prefill_ubatch_count(prompt_tokens: u32, ubatch_tokens: u32) -> f64 {
    if prompt_tokens == 0 {
        0.0
    } else if ubatch_tokens == 0 {
        1.0
    } else {
        prompt_tokens.div_ceil(ubatch_tokens) as f64
    }
}

/// KV cache memory architecture (`docs/research_models_and_math.md` §3.2–§3.3).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum KvCacheSpec {
    /// Standard Dense / MoE GQA / MQA / MHA:
    /// `M_KV(C) = 2 * num_layers * num_kv_heads * head_dim * b_kv * C`.
    StandardGqa {
        num_layers: u32,
        num_kv_heads: u32,
        /// Explicit `head_dim` from `config.json` (falling back to `hidden_size / H_q` only if absent).
        head_dim: u32,
    },
    /// Interleaved Sliding-Window Attention (`llama_kv_cache_iswa`, e.g., Gemma 2/3, Olmo 3,
    /// EXAONE 4, Trinity-Mini):
    /// `M_KV(C) = 2 * num_kv_heads * head_dim * b_kv * (global_layers * C + local_layers * min(C, W))`.
    InterleavedSwa {
        global_layers: u32,
        local_layers: u32,
        num_kv_heads: u32,
        head_dim: u32,
        sliding_window: u32,
    },
    /// Multi-head Latent Attention (`DeepSeek-V2-Lite`, DeepSeek-V2/V3/R1, GLM-4.7-Flash, arXiv:2405.04434):
    /// `M_KV(C) = num_layers * (kv_lora_rank + qk_rope_head_dim) * b_kv * C`.
    ///
    /// When both optional `qk_nope_head_dim` and `v_head_dim` are present, attention FLOPs use
    /// the uncompressed `Q*K^T + P*V` head-dimension sum `(qk_nope_head_dim + qk_rope_head_dim + v_head_dim)`
    /// (absorbed latent decode uses a different form); otherwise falls back to `2 * ModelSpec::head_dim`.
    Mla {
        num_layers: u32,
        kv_lora_rank: u32,
        qk_rope_head_dim: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        qk_nope_head_dim: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        v_head_dim: Option<u32>,
    },
    /// Canonical abstract GQA curve for model-agnostic LPR v1.0 solving:
    /// `40.5 * sqrt(P_B)` KiB/tok at FP16 (scaled by `b_kv / 2.0`).
    CanonicalGqaCurve { total_params_b: f64 },
}

impl KvCacheSpec {
    /// Constructs a Gemma 3 5:1 interleaved sliding-window KV spec (`sliding_window_pattern = 6`,
    /// where `global_layers = floor(num_layers / 6)` and `local_layers = num_layers - global_layers`).
    #[must_use]
    pub const fn gemma3_iswa(
        num_layers: u32,
        num_kv_heads: u32,
        head_dim: u32,
        sliding_window: u32,
    ) -> Self {
        let global_layers = num_layers / 6;
        let local_layers = num_layers - global_layers;
        Self::InterleavedSwa {
            global_layers,
            local_layers,
            num_kv_heads,
            head_dim,
            sliding_window,
        }
    }

    /// Constructs a Gemma 2 1:1 alternating sliding-window KV spec
    /// (`global_layers = num_layers / 2`, `local_layers = num_layers - global_layers`).
    #[must_use]
    pub const fn gemma2_iswa(
        num_layers: u32,
        num_kv_heads: u32,
        head_dim: u32,
        sliding_window: u32,
    ) -> Self {
        let global_layers = num_layers / 2;
        let local_layers = num_layers - global_layers;
        Self::InterleavedSwa {
            global_layers,
            local_layers,
            num_kv_heads,
            head_dim,
            sliding_window,
        }
    }

    /// Computes exact KV cache memory footprint in floating-point **bytes** at `context_tokens`.
    #[must_use]
    pub fn kv_cache_bytes_f64(&self, context_tokens: u32, kv_dtype: KvCacheDtype) -> f64 {
        if context_tokens == 0 {
            return 0.0;
        }
        let c = context_tokens as f64;
        let b_kv = kv_dtype.bytes_per_element();
        match *self {
            Self::StandardGqa {
                num_layers,
                num_kv_heads,
                head_dim,
            } => 2.0 * (num_layers as f64) * (num_kv_heads as f64) * (head_dim as f64) * b_kv * c,
            Self::InterleavedSwa {
                global_layers,
                local_layers,
                num_kv_heads,
                head_dim,
                sliding_window,
            } => {
                let c_local = context_tokens.min(sliding_window) as f64;
                let effective_layer_tokens =
                    (global_layers as f64) * c + (local_layers as f64) * c_local;
                2.0 * (num_kv_heads as f64) * (head_dim as f64) * b_kv * effective_layer_tokens
            }
            Self::Mla {
                num_layers,
                kv_lora_rank,
                qk_rope_head_dim,
                ..
            } => {
                let latent_dim = (kv_lora_rank as f64) + (qk_rope_head_dim as f64);
                (num_layers as f64) * latent_dim * b_kv * c
            }
            Self::CanonicalGqaCurve { total_params_b } => {
                let p = sanitize_non_neg(total_params_b);
                if p == 0.0 {
                    0.0
                } else {
                    canonical_kv_bytes_per_sqrt_pb(context_tokens, kv_dtype) * p.sqrt()
                }
            }
        }
    }

    /// Computes exact KV cache memory footprint in `u64` **bytes** at `context_tokens`.
    #[must_use]
    pub fn kv_cache_bytes(&self, context_tokens: u32, kv_dtype: KvCacheDtype) -> u64 {
        f64_to_u64_bytes(self.kv_cache_bytes_f64(context_tokens, kv_dtype))
    }
}

/// Returns the canonical GQA KV coefficient `b` in **bytes per `sqrt(P_B)`** for `context_tokens`
/// and `kv_dtype`, so `M_KV_canonical(P_B) = b * sqrt(P_B)`.
#[must_use]
pub fn canonical_kv_bytes_per_sqrt_pb(context_tokens: u32, kv_dtype: KvCacheDtype) -> f64 {
    if context_tokens == 0 {
        return 0.0;
    }
    CANONICAL_GQA_KV_FP16_KIB_PER_TOK_SQRT_PB
        * BYTES_PER_KIB
        * kv_dtype.ratio_vs_f16()
        * (context_tokens as f64)
}

/// Exact primary-source-verified routed-expert breakdown for sparse MoE models, enabling
/// analytical `llama.cpp` `--n-cpu-moe` (`-ncmoe K`) expert-offload modeling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MoeRoutingSpec {
    /// Number of transformer layers containing routed MoE experts (excluding leading dense layers).
    pub moe_layers: u32,
    /// Total routed-expert parameter count across all `moe_layers` in decimal billions.
    pub routed_expert_params_b: f64,
    /// Active routed-expert parameters read per token across all `moe_layers` in decimal billions.
    pub active_routed_params_b: f64,
}

impl MoeRoutingSpec {
    /// Returns true if the routed-expert metadata is finite and physically consistent.
    #[must_use]
    pub fn is_valid(self, total_params_b: f64, active_params_b: f64) -> bool {
        self.moe_layers > 0
            && self.routed_expert_params_b.is_finite()
            && self.active_routed_params_b.is_finite()
            && self.routed_expert_params_b > 0.0
            && self.active_routed_params_b > 0.0
            && self.active_routed_params_b <= self.routed_expert_params_b
            && self.routed_expert_params_b <= total_params_b
            && self.active_routed_params_b <= active_params_b
    }
}

/// Architectural geometry of a concrete or abstract LLM model for memory & Roofline evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSpec {
    /// Total parameter count in decimal billions (for multimodal models such as Gemma 3,
    /// text-only LLM parameter count matching standalone text GGUFs).
    pub total_params_b: f64,
    /// Active parameter count per token in decimal billions (`== total_params_b` for Dense;
    /// `< total_params_b` for sparse MoE). Clamped to `<= total_params_b` internally.
    pub active_params_b: f64,
    /// Total transformer layers `L` (used for `-ngl` layer offload and causal attention prefill FLOPs).
    pub num_layers: u32,
    /// Number of query attention heads `H_q` (`0` for abstract LPR models).
    pub num_attention_heads: u32,
    /// Explicit head dimension `d_h` (`0` for abstract LPR models).
    pub head_dim: u32,
    /// Exact KV cache architecture (`StandardGqa`, `InterleavedSwa`, `Mla`, or `CanonicalGqaCurve`).
    pub kv_spec: KvCacheSpec,
    /// Tokenizer vocabulary size (`0` if abstract).
    pub vocab_size: u32,
    /// Whether `token_embd.weight` and `output.weight` are tied.
    pub tied_embeddings: bool,
    /// Optional primary-source-verified routed-expert breakdown for sparse MoE `--n-cpu-moe` offload.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_routing: Option<MoeRoutingSpec>,
}

impl ModelSpec {
    /// Constructs a canonical abstract dense GQA model of size `params_b` billions for LPR v1.0.
    #[must_use]
    pub fn canonical_dense(params_b: f64) -> Self {
        let p = sanitize_non_neg(params_b);
        Self {
            total_params_b: p,
            active_params_b: p,
            num_layers: 0,
            num_attention_heads: 0,
            head_dim: 0,
            kv_spec: KvCacheSpec::CanonicalGqaCurve { total_params_b: p },
            vocab_size: 0,
            tied_embeddings: false,
            moe_routing: None,
        }
    }

    /// Sanitized total parameter count in billions (`>= 0.0`, finite).
    #[must_use]
    pub fn effective_total_params_b(&self) -> f64 {
        sanitize_non_neg(self.total_params_b)
    }

    /// Sanitized active parameter count in billions, strictly clamped so `P_active <= P_total`.
    #[must_use]
    pub fn effective_active_params_b(&self) -> f64 {
        let total = self.effective_total_params_b();
        if total == 0.0 {
            return 0.0;
        }
        sanitize_non_neg(self.active_params_b).min(total)
    }

    /// True if this architecture is a sparse Mixture-of-Experts model (`P_active < P_total`).
    #[must_use]
    pub fn is_moe(&self) -> bool {
        let total = self.effective_total_params_b();
        let active = self.effective_active_params_b();
        total > 0.0 && active > 0.0 && active < total * 0.999
    }

    /// Total offloadable layer units in `llama.cpp` (`L + 1`: `L` transformer blocks + `output.weight`,
    /// verified from `src/llama-model.cpp`). Returns `0` when `num_layers == 0`.
    #[must_use]
    pub const fn total_offloadable_layers(&self) -> u32 {
        if self.num_layers == 0 {
            0
        } else {
            self.num_layers.saturating_add(1)
        }
    }
}

/// Detailed byte-level memory requirement breakdown (`M_req = M_weights + M_KV + M_overhead`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryRequirement {
    /// GGUF weight payload in **bytes** (always uses `total_params_b`, including all MoE experts).
    pub weights_bytes: u64,
    /// KV cache allocation at target `context_tokens` in **bytes**.
    pub kv_cache_bytes: u64,
    /// Backend-specific runtime compute scratchpad + driver reserve in **bytes**.
    pub runtime_overhead_bytes: u64,
    /// Total required memory `weights_bytes + kv_cache_bytes + runtime_overhead_bytes` in **bytes**.
    pub total_required_bytes: u64,
}

/// Computes exact byte-level [`MemoryRequirement`] for `model` at `(quant, context_tokens, kv_dtype, backend)`.
#[must_use]
pub fn estimate_memory_requirement(
    model: &ModelSpec,
    quant: QuantFormat,
    context_tokens: u32,
    kv_dtype: KvCacheDtype,
    backend: BackendKind,
    config: &CalibrationConfig,
) -> MemoryRequirement {
    estimate_memory_requirement_for_slots(
        model,
        quant,
        context_tokens,
        kv_dtype,
        1,
        backend,
        config,
    )
}

/// Computes exact byte-level [`MemoryRequirement`] reserving `slots` concurrent KV cache windows
/// of `context_tokens` each (`M_KV_total = slots * M_KV(context_tokens, kv_dtype)`).
///
/// Multiplies the byte footprint directly (never `context_tokens * slots`) so sliding-window
/// [`KvCacheSpec::InterleavedSwa`] layers are never undercounted.
#[must_use]
pub fn estimate_memory_requirement_for_slots(
    model: &ModelSpec,
    quant: QuantFormat,
    context_tokens: u32,
    kv_dtype: KvCacheDtype,
    slots: u32,
    backend: BackendKind,
    config: &CalibrationConfig,
) -> MemoryRequirement {
    let total_p = model.effective_total_params_b();
    let weights_bytes =
        quant.weights_bytes_for_vocab(total_p, model.vocab_size, model.tied_embeddings);
    let slot_count = f64::from(slots.max(1));
    let kv_cache_bytes =
        f64_to_u64_bytes(model.kv_spec.kv_cache_bytes_f64(context_tokens, kv_dtype) * slot_count);
    let runtime_overhead_bytes = config.overhead_profile_for(backend).overhead_bytes(total_p);
    let total_required_bytes = weights_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(runtime_overhead_bytes);

    MemoryRequirement {
        weights_bytes,
        kv_cache_bytes,
        runtime_overhead_bytes,
        total_required_bytes,
    }
}

/// Effective GPU decode bandwidth in **bytes/sec** (`eta_bw * BW_meas`).
#[must_use]
pub fn effective_gpu_bandwidth_bytes_per_sec(
    gpu: &GpuAdapterInfo,
    bench: &GpuBenchmarkResult,
    config: &CalibrationConfig,
) -> f64 {
    bench.vram_bandwidth_bytes_per_sec() * config.eta_bw_for_gpu(gpu.memory_arch, gpu.compute_class)
}

/// Effective CPU decode bandwidth in **bytes/sec** (`eta_bw_cpu * BW_ram_meas`).
#[must_use]
pub fn effective_cpu_bandwidth_bytes_per_sec(
    bench: &CpuBenchmarkResult,
    config: &CalibrationConfig,
) -> f64 {
    bench.ram_bandwidth_bytes_per_sec() * config.eta_bw_for_cpu()
}

/// Effective GPU prefill compute throughput in **FLOP/s** (`k_comp_vs_fp32 * F_fp32_meas`, before `tau`).
#[must_use]
pub fn effective_gpu_prefill_flops_per_sec(
    gpu: &GpuAdapterInfo,
    bench: &GpuBenchmarkResult,
    config: &CalibrationConfig,
) -> f64 {
    bench.fp32_flops_per_sec() * config.k_comp_for_gpu(gpu.compute_class)
}

/// Effective CPU prefill compute throughput in **FLOP/s** (before `tau`).
///
/// Directly measured Q4/INT8 dot-product throughput (`int8_ops * eta_comp_cpu_int8`,
/// default `0.40`, calibrated against pure-CPU `llama-bench` runs in
/// `docs/research_models_and_math.md` §4.1–§4.2) is strictly primary whenever present
/// and positive (matching [`CpuBenchmarkResult::int8_gops`]). Falls back to
/// `fp32_flops * k_comp_cpu_vs_fp32` (default `0.85`) only when `int8_gops` is `None`
/// or non-positive.
#[must_use]
pub fn effective_cpu_prefill_flops_per_sec(
    bench: &CpuBenchmarkResult,
    config: &CalibrationConfig,
) -> f64 {
    if let Some(int8_ops) = bench.int8_ops_per_sec() {
        int8_ops * config.eta_comp_for_cpu_int8()
    } else {
        bench.fp32_flops_per_sec() * config.k_comp_for_cpu_fp32()
    }
}

/// Active bytes streamed per autoregressive decode token (`M_active_weights + M_KV_read(S_eval)`).
#[must_use]
pub fn decode_bytes_per_token_f64(
    model: &ModelSpec,
    quant: QuantFormat,
    kv_eval_tokens: u32,
    kv_dtype: KvCacheDtype,
) -> f64 {
    let active_weights = quant.weights_bytes_for_vocab_f64(
        model.effective_active_params_b(),
        model.vocab_size,
        model.tied_embeddings,
    );
    let kv_read = model.kv_spec.kv_cache_bytes_f64(kv_eval_tokens, kv_dtype);
    active_weights + kv_read
}

/// FLOPs required per single autoregressive decode token (`2 * P_active + attention_flops`).
///
/// Accounts for sliding-window bounds on [`KvCacheSpec::InterleavedSwa`]:
/// `global_layers * S_eval + local_layers * min(S_eval, W)`.
#[must_use]
pub fn decode_flops_per_token(model: &ModelSpec, kv_eval_tokens: u32) -> f64 {
    let linear_flops = 2.0 * model.effective_active_params_b() * PARAMS_PER_BILLION;
    let effective_layer_tokens = match model.kv_spec {
        KvCacheSpec::InterleavedSwa {
            global_layers,
            local_layers,
            sliding_window,
            ..
        } => {
            (global_layers as f64) * (kv_eval_tokens as f64)
                + (local_layers as f64) * (kv_eval_tokens.min(sliding_window) as f64)
        }
        _ => (model.num_layers as f64) * (kv_eval_tokens as f64),
    };
    let attn_flops = match model.kv_spec {
        KvCacheSpec::Mla {
            qk_rope_head_dim,
            qk_nope_head_dim: Some(nope),
            v_head_dim: Some(v),
            ..
        } => {
            2.0 * effective_layer_tokens
                * (model.num_attention_heads as f64)
                * ((nope + qk_rope_head_dim + v) as f64)
        }
        _ => {
            4.0 * effective_layer_tokens
                * (model.num_attention_heads as f64)
                * (model.head_dim as f64)
        }
    };
    linear_flops + attn_flops
}

/// Roofline decode throughput (`tok/s`) for a single device (pure VRAM, pure UMA iGPU, or pure CPU RAM).
///
/// Implements Yuan et al. (2024) / Pope et al. (2023):
/// `TPS = min(BW_eff / (M_active_weights + M_KV_read(S_eval)), C_eff / FLOPs_per_tok)`.
/// Returns `0.0` safely on zero/non-finite bandwidth, compute, or active parameters.
#[must_use]
pub fn decode_tps_single_device(
    model: &ModelSpec,
    quant: QuantFormat,
    kv_eval_tokens: u32,
    kv_dtype: KvCacheDtype,
    effective_bw_bytes_per_sec: f64,
    effective_compute_flops_per_sec: f64,
) -> f64 {
    let bw = sanitize_non_neg(effective_bw_bytes_per_sec);
    let comp = sanitize_non_neg(effective_compute_flops_per_sec);
    if bw == 0.0 || comp == 0.0 {
        return 0.0;
    }

    let m_read = decode_bytes_per_token_f64(model, quant, kv_eval_tokens, kv_dtype);
    let flops = decode_flops_per_token(model, kv_eval_tokens);
    if m_read <= 0.0 || flops <= 0.0 {
        return 0.0;
    }

    let t_mem = m_read / bw;
    let t_comp = flops / comp;
    let t_tok = t_mem.max(t_comp);
    if t_tok > 0.0 && t_tok.is_finite() {
        1.0 / t_tok
    } else {
        0.0
    }
}

/// Serial harmonic-mean decode throughput (`tok/s`) for explicit `-ngl` Hybrid GPU+CPU Layer-Split
/// (`docs/research_models_and_math.md` §4.3 Regime A, verified from `src/llama-model.cpp`).
///
/// - `gpu_layer_fraction` (`alpha` in `[0.0, 1.0]`) = `ngl / (L + 1)`.
/// - When `alpha <= 0.0`: reduces cleanly to pure CPU RAM with zero sync penalty.
/// - When `alpha >= 1.0`: reduces cleanly to pure GPU VRAM with zero sync penalty.
/// - When `0.0 < alpha < 1.0`:
///   `T_tok = T_gpu_stage(alpha) + T_cpu_stage(1 - alpha) + T_sync`, `TPS = 1 / T_tok`.
///   Weights NEVER stream across PCIe; only the single-token hidden-state vector crosses once.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn decode_tps_hybrid(
    model: &ModelSpec,
    quant: QuantFormat,
    kv_eval_tokens: u32,
    kv_dtype: KvCacheDtype,
    gpu_layer_fraction: f64,
    effective_gpu_bw_bytes_per_sec: f64,
    effective_gpu_compute_flops_per_sec: f64,
    effective_cpu_bw_bytes_per_sec: f64,
    effective_cpu_compute_flops_per_sec: f64,
    config: &CalibrationConfig,
) -> f64 {
    if !gpu_layer_fraction.is_finite() {
        return 0.0;
    }
    let alpha = gpu_layer_fraction.clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return decode_tps_single_device(
            model,
            quant,
            kv_eval_tokens,
            kv_dtype,
            effective_cpu_bw_bytes_per_sec,
            effective_cpu_compute_flops_per_sec,
        );
    }
    if alpha >= 1.0 {
        return decode_tps_single_device(
            model,
            quant,
            kv_eval_tokens,
            kv_dtype,
            effective_gpu_bw_bytes_per_sec,
            effective_gpu_compute_flops_per_sec,
        );
    }

    let bw_gpu = sanitize_non_neg(effective_gpu_bw_bytes_per_sec);
    let c_gpu = sanitize_non_neg(effective_gpu_compute_flops_per_sec);
    let bw_cpu = sanitize_non_neg(effective_cpu_bw_bytes_per_sec);
    let c_cpu = sanitize_non_neg(effective_cpu_compute_flops_per_sec);
    if bw_gpu == 0.0 || c_gpu == 0.0 || bw_cpu == 0.0 || c_cpu == 0.0 {
        return 0.0;
    }

    let m_read = decode_bytes_per_token_f64(model, quant, kv_eval_tokens, kv_dtype);
    let flops = decode_flops_per_token(model, kv_eval_tokens);
    if m_read <= 0.0 || flops <= 0.0 {
        return 0.0;
    }

    let cpu_fraction = 1.0 - alpha;
    let t_gpu = (alpha * m_read / bw_gpu).max(alpha * flops / c_gpu);
    let t_cpu = (cpu_fraction * m_read / bw_cpu).max(cpu_fraction * flops / c_cpu);
    let t_sync = config.hybrid_sync_latency_seconds();
    let t_tok = t_gpu + t_cpu + t_sync;

    if t_tok > 0.0 && t_tok.is_finite() {
        1.0 / t_tok
    } else {
        0.0
    }
}

/// Optimal memory placement for running a concrete model on a system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionPlacement {
    /// Fits completely inside discrete GPU local VRAM (`-ngl <L+1>`).
    PureVram,
    /// Fits completely inside integrated GPU UMA local budget (`-ngl <L+1>`).
    UnifiedUmaGpu,
    /// Executes entirely on host CPU from System RAM (`-ngl 0`).
    PureCpuRam,
    /// Explicit `-ngl k` partial GPU+CPU offload on a discrete GPU (`0 < gpu_layers < total_offloadable_layers`).
    HybridLayerSplit {
        gpu_layers: u32,
        total_offloadable_layers: u32,
    },
    /// Analytical `llama.cpp` `-ncmoe K` offload keeping attention/KV/dense/shared weights on
    /// discrete GPU VRAM and moving `K` layers' routed MoE experts to host System RAM.
    HybridMoeOffload {
        cpu_moe_layers: u32,
        total_moe_layers: u32,
    },
    /// Model does not fit within available physical memory pools.
    DoesNotFit,
}

impl ExecutionPlacement {
    /// Returns the GPU offload fraction `alpha` in `[0.0, 1.0]`.
    #[must_use]
    pub fn gpu_fraction(self) -> f64 {
        match self {
            Self::PureVram | Self::UnifiedUmaGpu => 1.0,
            Self::PureCpuRam | Self::DoesNotFit => 0.0,
            Self::HybridLayerSplit {
                gpu_layers,
                total_offloadable_layers,
            } => {
                if total_offloadable_layers == 0 {
                    0.0
                } else {
                    (gpu_layers as f64 / total_offloadable_layers as f64).clamp(0.0, 1.0)
                }
            }
            Self::HybridMoeOffload {
                cpu_moe_layers,
                total_moe_layers,
            } => {
                if total_moe_layers == 0 {
                    0.0
                } else {
                    let gpu_moe = total_moe_layers.saturating_sub(cpu_moe_layers);
                    (gpu_moe as f64 / total_moe_layers as f64).clamp(0.0, 1.0)
                }
            }
        }
    }

    /// Recommended `llama.cpp` `-ngl` flag value (`None` if [`DoesNotFit`](Self::DoesNotFit)).
    #[must_use]
    pub const fn recommended_ngl(self, total_offloadable_layers: u32) -> Option<u32> {
        match self {
            Self::PureVram | Self::UnifiedUmaGpu | Self::HybridMoeOffload { .. } => {
                if total_offloadable_layers > 0 {
                    Some(total_offloadable_layers)
                } else {
                    Some(99)
                }
            }
            Self::PureCpuRam => Some(0),
            Self::HybridLayerSplit { gpu_layers, .. } => Some(gpu_layers),
            Self::DoesNotFit => None,
        }
    }

    /// Recommended `llama.cpp` `--n-cpu-moe` (`-ncmoe`) value when [`HybridMoeOffload`](Self::HybridMoeOffload).
    #[must_use]
    pub const fn recommended_ncmoe(self) -> Option<u32> {
        match self {
            Self::HybridMoeOffload { cpu_moe_layers, .. } => Some(cpu_moe_layers),
            _ => None,
        }
    }
}

/// Applies optional additive per-token decode launch overhead (`T_tok = 1 / tps + launch_seconds`).
#[must_use]
pub fn apply_decode_launch_overhead(tps: f64, launch_seconds: f64) -> f64 {
    let clean_tps = sanitize_non_neg(tps);
    let clean_launch = sanitize_non_neg(launch_seconds);
    if clean_tps == 0.0 {
        return 0.0;
    }
    if clean_launch == 0.0 {
        return clean_tps;
    }
    let t_tok = (1.0 / clean_tps) + clean_launch;
    if t_tok > 0.0 && t_tok.is_finite() {
        1.0 / t_tok
    } else {
        0.0
    }
}

/// Computes minimum `llama.cpp` `--n-cpu-moe` (`1..=moe_layers`) so non-routed weights, KV cache,
/// GPU runtime reserve, and remaining routed-expert layers fit strictly inside discrete GPU VRAM.
///
/// Returns `None` if the model lacks valid [`MoeRoutingSpec`], already fits fully in VRAM, or
/// cannot fit its attention/dense/KV/reserve skeleton even with all MoE experts on CPU.
#[must_use]
pub fn min_cpu_moe_layers(
    model: &ModelSpec,
    quant: QuantFormat,
    gpu_req: &MemoryRequirement,
    gpu_usable_vram_bytes: u64,
) -> Option<u32> {
    let routing = model.moe_routing?;
    if !routing.is_valid(
        model.effective_total_params_b(),
        model.effective_active_params_b(),
    ) || gpu_usable_vram_bytes == 0
        || gpu_req.total_required_bytes <= gpu_usable_vram_bytes
    {
        return None;
    }
    let routed_total_bytes =
        quant.effective_bytes_per_param() * PARAMS_PER_BILLION * routing.routed_expert_params_b;
    let routed_total_u64 = f64_to_u64_bytes(routed_total_bytes).min(gpu_req.weights_bytes);
    let non_routed_gpu_bytes = gpu_req
        .total_required_bytes
        .saturating_sub(routed_total_u64);
    if non_routed_gpu_bytes > gpu_usable_vram_bytes || routed_total_bytes <= 0.0 {
        return None;
    }
    let deficit_bytes = gpu_req
        .total_required_bytes
        .saturating_sub(gpu_usable_vram_bytes) as f64;
    let bytes_per_moe_layer = routed_total_bytes / (routing.moe_layers as f64);
    let needed = (deficit_bytes / bytes_per_moe_layer).ceil() as u32;
    Some(needed.clamp(1, routing.moe_layers))
}

/// Analytical serial decode throughput (`tok/s`) for `llama.cpp` `--n-cpu-moe K`.
///
/// Attention, KV cache, dense layers, shared experts, embeddings, and `(M - K)` layers' active
/// routed experts run on GPU VRAM; `K` layers' active routed experts stream from System RAM.
/// Uses `1 * hybrid_sync_latency_ms` as an optimistic analytical floor (pending paired dGPU
/// `llama-bench -ncmoe` calibration) plus optional `decode_launch_overhead_ms`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn decode_tps_moe_offload(
    model: &ModelSpec,
    quant: QuantFormat,
    kv_eval_tokens: u32,
    kv_dtype: KvCacheDtype,
    cpu_moe_layers: u32,
    effective_gpu_bw_bytes_per_sec: f64,
    effective_gpu_compute_flops_per_sec: f64,
    effective_cpu_bw_bytes_per_sec: f64,
    effective_cpu_compute_flops_per_sec: f64,
    config: &CalibrationConfig,
) -> f64 {
    let Some(routing) = model.moe_routing else {
        return 0.0;
    };
    if !routing.is_valid(
        model.effective_total_params_b(),
        model.effective_active_params_b(),
    ) {
        return 0.0;
    }
    let k = cpu_moe_layers.min(routing.moe_layers);
    let bw_gpu = sanitize_non_neg(effective_gpu_bw_bytes_per_sec);
    let c_gpu = sanitize_non_neg(effective_gpu_compute_flops_per_sec);
    let bw_cpu = sanitize_non_neg(effective_cpu_bw_bytes_per_sec);
    let c_cpu = sanitize_non_neg(effective_cpu_compute_flops_per_sec);
    if k == 0 {
        let base = decode_tps_single_device(model, quant, kv_eval_tokens, kv_dtype, bw_gpu, c_gpu);
        return apply_decode_launch_overhead(base, config.decode_launch_overhead_seconds());
    }
    if bw_gpu == 0.0 || c_gpu == 0.0 || bw_cpu == 0.0 || c_cpu == 0.0 {
        return 0.0;
    }

    let cpu_frac = (k as f64) / (routing.moe_layers as f64);
    let active_routed_bytes =
        quant.effective_bytes_per_param() * PARAMS_PER_BILLION * routing.active_routed_params_b;
    let total_read = decode_bytes_per_token_f64(model, quant, kv_eval_tokens, kv_dtype);
    let cpu_read = (cpu_frac * active_routed_bytes).min(total_read);
    let gpu_read = (total_read - cpu_read).max(0.0);

    let total_flops = decode_flops_per_token(model, kv_eval_tokens);
    let cpu_flops =
        (cpu_frac * 2.0 * routing.active_routed_params_b * PARAMS_PER_BILLION).min(total_flops);
    let gpu_flops = (total_flops - cpu_flops).max(0.0);

    let t_gpu = (gpu_read / bw_gpu).max(gpu_flops / c_gpu);
    let t_cpu = (cpu_read / bw_cpu).max(cpu_flops / c_cpu);
    let t_sync = config.hybrid_sync_latency_seconds();
    let t_tok = t_gpu + t_cpu + t_sync + config.decode_launch_overhead_seconds();
    if t_tok > 0.0 && t_tok.is_finite() {
        1.0 / t_tok
    } else {
        0.0
    }
}

/// Analytical Roofline TTFT estimate for `llama.cpp` `--n-cpu-moe K`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn estimate_prefill_moe_offload(
    model: &ModelSpec,
    quant: QuantFormat,
    prompt_tokens: u32,
    kv_dtype: KvCacheDtype,
    cpu_moe_layers: u32,
    effective_gpu_bw_bytes_per_sec: f64,
    effective_gpu_compute_flops_per_sec: f64,
    gpu_thermal_stability_ratio: Option<f64>,
    effective_cpu_bw_bytes_per_sec: f64,
    effective_cpu_compute_flops_per_sec: f64,
    cpu_thermal_stability_ratio: Option<f64>,
    config: &CalibrationConfig,
) -> PrefillEstimate {
    let Some(routing) = model.moe_routing else {
        return estimate_prefill_single_device(
            model,
            quant,
            prompt_tokens,
            kv_dtype,
            effective_gpu_bw_bytes_per_sec,
            effective_gpu_compute_flops_per_sec,
            gpu_thermal_stability_ratio,
            config,
        );
    };
    if !routing.is_valid(
        model.effective_total_params_b(),
        model.effective_active_params_b(),
    ) {
        return estimate_prefill_single_device(
            model,
            quant,
            prompt_tokens,
            kv_dtype,
            effective_gpu_bw_bytes_per_sec,
            effective_gpu_compute_flops_per_sec,
            gpu_thermal_stability_ratio,
            config,
        );
    }

    let k = cpu_moe_layers.min(routing.moe_layers);
    let tau_gpu = resolve_prefill_tau(prompt_tokens, gpu_thermal_stability_ratio, config);
    let tau_cpu = resolve_prefill_tau(prompt_tokens, cpu_thermal_stability_ratio, config);
    if k == 0 {
        return estimate_prefill_single_device(
            model,
            quant,
            prompt_tokens,
            kv_dtype,
            effective_gpu_bw_bytes_per_sec,
            effective_gpu_compute_flops_per_sec,
            gpu_thermal_stability_ratio,
            config,
        );
    }
    if prompt_tokens == 0 {
        return PrefillEstimate {
            ttft_seconds: Some(0.0),
            prefill_tps: 0.0,
            compute_time_seconds: 0.0,
            memory_time_seconds: 0.0,
            tau_applied: tau_gpu,
            regime: RooflineRegime::HybridSerial,
        };
    }

    let bw_gpu = sanitize_non_neg(effective_gpu_bw_bytes_per_sec);
    let c_gpu = sanitize_non_neg(effective_gpu_compute_flops_per_sec);
    let bw_cpu = sanitize_non_neg(effective_cpu_bw_bytes_per_sec);
    let c_cpu = sanitize_non_neg(effective_cpu_compute_flops_per_sec);
    if bw_gpu == 0.0 || c_gpu == 0.0 || bw_cpu == 0.0 || c_cpu == 0.0 {
        return PrefillEstimate {
            ttft_seconds: None,
            prefill_tps: 0.0,
            compute_time_seconds: 0.0,
            memory_time_seconds: 0.0,
            tau_applied: tau_gpu,
            regime: RooflineRegime::Unrunnable,
        };
    }

    let cpu_frac = (k as f64) / (routing.moe_layers as f64);
    let n_ubatches = prefill_ubatch_count(prompt_tokens, config.prefill_ubatch_tokens);
    let total_flops = prefill_total_flops(model, prompt_tokens);
    let cpu_flops = (cpu_frac
        * 2.0
        * routing.active_routed_params_b
        * PARAMS_PER_BILLION
        * (prompt_tokens as f64))
        .min(total_flops);
    let gpu_flops = (total_flops - cpu_flops).max(0.0);

    let total_mem_bytes = prefill_memory_bytes_f64(
        model,
        quant,
        prompt_tokens,
        kv_dtype,
        config.prefill_ubatch_tokens,
    );
    let cpu_routed_pass_bytes = quant.effective_bytes_per_param()
        * PARAMS_PER_BILLION
        * routing.active_routed_params_b
        * cpu_frac;
    let cpu_mem_bytes = (cpu_routed_pass_bytes * n_ubatches).min(total_mem_bytes);
    let gpu_mem_bytes = (total_mem_bytes - cpu_mem_bytes).max(0.0);

    let t_comp_gpu = gpu_flops / (tau_gpu * c_gpu);
    let t_mem_gpu = gpu_mem_bytes / bw_gpu;
    let t_gpu = t_comp_gpu.max(t_mem_gpu);

    let t_comp_cpu = cpu_flops / (tau_cpu * c_cpu);
    let t_mem_cpu = cpu_mem_bytes / bw_cpu;
    let t_cpu = t_comp_cpu.max(t_mem_cpu);

    let t_sync = n_ubatches * config.hybrid_sync_latency_seconds();
    let ttft = t_gpu + t_cpu + t_sync;
    if !ttft.is_finite() {
        return PrefillEstimate {
            ttft_seconds: None,
            prefill_tps: 0.0,
            compute_time_seconds: 0.0,
            memory_time_seconds: 0.0,
            tau_applied: tau_gpu,
            regime: RooflineRegime::Unrunnable,
        };
    }

    let prefill_tps = if ttft > 0.0 {
        (prompt_tokens as f64) / ttft
    } else {
        0.0
    };
    let gpu_weight = if total_flops > 0.0 {
        gpu_flops / total_flops
    } else {
        1.0
    };

    PrefillEstimate {
        ttft_seconds: Some(ttft),
        prefill_tps,
        compute_time_seconds: t_comp_gpu + t_comp_cpu,
        memory_time_seconds: t_mem_gpu + t_mem_cpu + t_sync,
        tau_applied: gpu_weight * tau_gpu + (1.0 - gpu_weight) * tau_cpu,
        regime: RooflineRegime::HybridSerial,
    }
}

/// Computes maximum safe `-ngl` layer count (`0..=L+1`) that fits strictly inside discrete GPU
/// local VRAM without overflowing into host RAM (e.g., Windows WDDM Shared GPU Memory).
///
/// Per `src/llama-model.cpp` (`i_gpu_start = max(L + 1 - ngl, 0)`), total offloadable units equal
/// `L + 1` (`L` transformer layers + `output.weight`).
#[must_use]
pub fn max_safe_gpu_layers(
    model: &ModelSpec,
    gpu_req: &MemoryRequirement,
    gpu_usable_vram_bytes: u64,
) -> u32 {
    let total_units = model.total_offloadable_layers();
    if total_units == 0 || gpu_usable_vram_bytes == 0 {
        return 0;
    }
    if gpu_req.total_required_bytes <= gpu_usable_vram_bytes {
        return total_units;
    }
    if gpu_usable_vram_bytes <= gpu_req.runtime_overhead_bytes {
        return 0;
    }
    let layer_pool = gpu_usable_vram_bytes - gpu_req.runtime_overhead_bytes;
    let payload_bytes = gpu_req.weights_bytes.saturating_add(gpu_req.kv_cache_bytes);
    if payload_bytes == 0 {
        return total_units;
    }
    let bytes_per_unit = (payload_bytes as f64) / (total_units as f64);
    let layers = ((layer_pool as f64) / bytes_per_unit).floor() as u32;
    // Strictly less than `total_units` because full model did not fit in `gpu_usable_vram_bytes`.
    layers.min(total_units.saturating_sub(1))
}

/// Discrete-GPU VRAM overflow / Windows WDDM Shared-GPU-Memory spill risk assessment (`docs/research_models_and_math.md` §4.3 Regime B).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WddmSpillAssessment {
    /// True when full GPU offload (`-ngl 99`) would exceed discrete local VRAM (`LOCAL.Budget`).
    pub at_risk: bool,
    /// Overflow bytes beyond discrete local VRAM (`0` when `at_risk == false`).
    pub spill_bytes: u64,
    /// Fraction of required model footprint forced across PCIe (`[0.0, 1.0]`).
    pub spill_fraction: f64,
    /// True if Windows WDDM `SharedSystemMemory` / `NON_LOCAL` is large enough to silently accept
    /// the overflow (causing catastrophic PCIe thrashing instead of a clean OOM error).
    pub silent_wddm_virtualization_likely: bool,
    /// Estimated catastrophic decode TPS (`tok/s`) if allowed to spill via WDDM Shared Memory.
    pub estimated_spilled_tps: Option<f64>,
    /// Safe `-ngl` limit to stay strictly within physical local VRAM.
    pub recommended_max_ngl: u32,
}

impl WddmSpillAssessment {
    /// Clean no-risk assessment (e.g., model fits in local VRAM, UMA iGPU, or CPU-only).
    #[must_use]
    pub const fn none(recommended_max_ngl: u32) -> Self {
        Self {
            at_risk: false,
            spill_bytes: 0,
            spill_fraction: 0.0,
            silent_wddm_virtualization_likely: false,
            estimated_spilled_tps: None,
            recommended_max_ngl,
        }
    }
}

/// Evaluates whether attempting full GPU offload on a discrete GPU exceeds local VRAM (risking
/// OOM or Windows WDDM Shared-GPU-Memory PCIe thrashing) and estimates the Regime B decode cliff.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn assess_wddm_spill_risk(
    model: &ModelSpec,
    quant: QuantFormat,
    kv_eval_tokens: u32,
    kv_dtype: KvCacheDtype,
    gpu_req: &MemoryRequirement,
    gpu_memory_arch: GpuMemoryArchitecture,
    gpu_usable_vram_bytes: u64,
    wddm_shared_spill_pool_bytes: u64,
    effective_gpu_bw_bytes_per_sec: f64,
    pcie_unidirectional_gb_s: Option<f64>,
    config: &CalibrationConfig,
) -> WddmSpillAssessment {
    let max_ngl = max_safe_gpu_layers(model, gpu_req, gpu_usable_vram_bytes);

    // UMA APUs share System RAM natively; discrete VRAM spill only applies to Discrete GPUs.
    if gpu_memory_arch != GpuMemoryArchitecture::Discrete
        || gpu_req.total_required_bytes <= gpu_usable_vram_bytes
        || gpu_req.total_required_bytes == 0
    {
        return WddmSpillAssessment::none(max_ngl);
    }

    let spill_bytes = gpu_req
        .total_required_bytes
        .saturating_sub(gpu_usable_vram_bytes);
    let spill_fraction =
        ((spill_bytes as f64) / (gpu_req.total_required_bytes as f64)).clamp(0.0, 1.0);
    let silent_wddm_virtualization_likely =
        wddm_shared_spill_pool_bytes > 0 && spill_bytes <= wddm_shared_spill_pool_bytes;

    let pcie_gb_s = pcie_unidirectional_gb_s
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(config.default_pcie_gb_s);
    let bw_spill = sanitize_unit_positive(config.wddm_pcie_spill_efficiency)
        * sanitize_non_neg(pcie_gb_s)
        * BYTES_PER_DECIMAL_GB;
    let bw_gpu = sanitize_non_neg(effective_gpu_bw_bytes_per_sec);
    let m_read = decode_bytes_per_token_f64(model, quant, kv_eval_tokens, kv_dtype);

    let estimated_spilled_tps = if bw_spill > 0.0 && m_read > 0.0 {
        let local_fraction = 1.0 - spill_fraction;
        let t_local = if local_fraction > 0.0 {
            if bw_gpu > 0.0 {
                (local_fraction * m_read) / bw_gpu
            } else {
                return WddmSpillAssessment {
                    at_risk: true,
                    spill_bytes,
                    spill_fraction,
                    silent_wddm_virtualization_likely,
                    estimated_spilled_tps: None,
                    recommended_max_ngl: max_ngl,
                };
            }
        } else {
            0.0
        };
        let t_spill = (spill_fraction * m_read) / bw_spill;
        let t_fault = config.wddm_page_fault_latency_seconds();
        let t_total = t_local + t_spill + t_fault;
        if t_total > 0.0 && t_total.is_finite() {
            Some(1.0 / t_total)
        } else {
            None
        }
    } else {
        None
    };

    WddmSpillAssessment {
        at_risk: true,
        spill_bytes,
        spill_fraction,
        silent_wddm_virtualization_likely,
        estimated_spilled_tps,
        recommended_max_ngl: max_ngl,
    }
}

/// Governing Roofline regime during prompt prefill.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RooflineRegime {
    /// Prefill latency is limited by effective compute throughput (`T_compute >= T_memory`).
    ComputeBound,
    /// Prefill latency is limited by off-chip memory bandwidth (`T_memory > T_compute`).
    MemoryBandwidthBound,
    /// Serial GPU + CPU hybrid layer split (`T_gpu_roofline + T_cpu_roofline + T_sync`).
    HybridSerial,
    /// Hardware cannot execute prefill (zero bandwidth or zero compute).
    Unrunnable,
}

/// Roofline Time-to-First-Token (TTFT) and prompt prefill throughput estimate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PrefillEstimate {
    /// Predicted TTFT in **seconds** (`None` if [`RooflineRegime::Unrunnable`]; guaranteed finite `>= 0.0` when `Some`).
    pub ttft_seconds: Option<f64>,
    /// Effective prompt processing rate in **tokens/sec** (`0.0` when `prompt_tokens == 0` or unrunnable).
    pub prefill_tps: f64,
    /// Compute-bound roofline component `T_compute` in **seconds** (`0.0` when unrunnable).
    pub compute_time_seconds: f64,
    /// Memory-bandwidth-bound roofline component `T_memory` in **seconds** (`0.0` when unrunnable).
    pub memory_time_seconds: f64,
    /// Effective clamped `tau` (`[0.25, 1.0]`) applied to prefill compute.
    pub tau_applied: f64,
    /// Dominant Roofline regime.
    pub regime: RooflineRegime,
}

impl PrefillEstimate {
    /// Returns `ttft_seconds` or `f64::INFINITY` when unrunnable.
    #[must_use]
    pub fn ttft_or_inf(&self) -> f64 {
        self.ttft_seconds.unwrap_or(f64::INFINITY)
    }
}

/// Total prefill FLOPs for a causal prompt of length `prompt_tokens` (Yuan et al. 2024 / doc §1.4).
///
/// For standard full attention: `2 * P_active * S + 2 * L * S^2 * H_q * d_h`.
/// For [`KvCacheSpec::InterleavedSwa`]: local sliding-window layers integrate causal pairs capped
/// at `c_w = min(S, W)`, contributing `2 * (2 * S * c_w - c_w^2) * H_q * d_h` per local layer.
#[must_use]
pub fn prefill_total_flops(model: &ModelSpec, prompt_tokens: u32) -> f64 {
    if prompt_tokens == 0 {
        return 0.0;
    }
    let s = prompt_tokens as f64;
    let linear_flops = 2.0 * model.effective_active_params_b() * PARAMS_PER_BILLION * s;
    let effective_pair_area = match model.kv_spec {
        KvCacheSpec::InterleavedSwa {
            global_layers,
            local_layers,
            sliding_window,
            ..
        } => {
            let c_w = prompt_tokens.min(sliding_window) as f64;
            (global_layers as f64) * s * s + (local_layers as f64) * (2.0 * s * c_w - c_w * c_w)
        }
        _ => (model.num_layers as f64) * s * s,
    };
    let causal_attn_flops = match model.kv_spec {
        KvCacheSpec::Mla {
            qk_rope_head_dim,
            qk_nope_head_dim: Some(nope),
            v_head_dim: Some(v),
            ..
        } => {
            effective_pair_area
                * (model.num_attention_heads as f64)
                * ((nope + qk_rope_head_dim + v) as f64)
        }
        _ => {
            2.0 * effective_pair_area * (model.num_attention_heads as f64) * (model.head_dim as f64)
        }
    };
    linear_flops + causal_attn_flops
}

/// Total off-chip memory bytes moved during prompt prefill across `n_ubatches` micro-batches
/// (`M_active_weights * n_ubatches + M_KV(S_prompt)`).
#[must_use]
pub fn prefill_memory_bytes_f64(
    model: &ModelSpec,
    quant: QuantFormat,
    prompt_tokens: u32,
    kv_dtype: KvCacheDtype,
    ubatch_tokens: u32,
) -> f64 {
    if prompt_tokens == 0 {
        return 0.0;
    }
    let n_ubatches = prefill_ubatch_count(prompt_tokens, ubatch_tokens);
    let active_weights = quant.weights_bytes_for_vocab_f64(
        model.effective_active_params_b(),
        model.vocab_size,
        model.tied_embeddings,
    );
    let kv_write = model.kv_spec.kv_cache_bytes_f64(prompt_tokens, kv_dtype);
    active_weights * n_ubatches + kv_write
}

/// Roofline TTFT estimate (`TTFT = max(T_compute, T_memory)`) on a single device.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn estimate_prefill_single_device(
    model: &ModelSpec,
    quant: QuantFormat,
    prompt_tokens: u32,
    kv_dtype: KvCacheDtype,
    effective_bw_bytes_per_sec: f64,
    effective_compute_flops_per_sec: f64,
    thermal_stability_ratio: Option<f64>,
    config: &CalibrationConfig,
) -> PrefillEstimate {
    let tau = resolve_prefill_tau(prompt_tokens, thermal_stability_ratio, config);
    if prompt_tokens == 0 {
        return PrefillEstimate {
            ttft_seconds: Some(0.0),
            prefill_tps: 0.0,
            compute_time_seconds: 0.0,
            memory_time_seconds: 0.0,
            tau_applied: tau,
            regime: RooflineRegime::ComputeBound,
        };
    }

    let bw = sanitize_non_neg(effective_bw_bytes_per_sec);
    let comp = sanitize_non_neg(effective_compute_flops_per_sec);
    if model.effective_active_params_b() == 0.0 || bw == 0.0 || comp == 0.0 {
        return PrefillEstimate {
            ttft_seconds: None,
            prefill_tps: 0.0,
            compute_time_seconds: 0.0,
            memory_time_seconds: 0.0,
            tau_applied: tau,
            regime: RooflineRegime::Unrunnable,
        };
    }

    let total_flops = prefill_total_flops(model, prompt_tokens);
    let total_mem_bytes = prefill_memory_bytes_f64(
        model,
        quant,
        prompt_tokens,
        kv_dtype,
        config.prefill_ubatch_tokens,
    );

    let compute_time_seconds = total_flops / (tau * comp);
    let memory_time_seconds = total_mem_bytes / bw;
    let ttft = compute_time_seconds.max(memory_time_seconds);
    if !ttft.is_finite() {
        return PrefillEstimate {
            ttft_seconds: None,
            prefill_tps: 0.0,
            compute_time_seconds: 0.0,
            memory_time_seconds: 0.0,
            tau_applied: tau,
            regime: RooflineRegime::Unrunnable,
        };
    }

    let regime = if compute_time_seconds >= memory_time_seconds {
        RooflineRegime::ComputeBound
    } else {
        RooflineRegime::MemoryBandwidthBound
    };
    let prefill_tps = if ttft > 0.0 {
        (prompt_tokens as f64) / ttft
    } else {
        0.0
    };

    PrefillEstimate {
        ttft_seconds: Some(ttft),
        prefill_tps,
        compute_time_seconds,
        memory_time_seconds,
        tau_applied: tau,
        regime,
    }
}

/// Roofline TTFT estimate for explicit `-ngl` Hybrid GPU+CPU Layer-Split.
///
/// Serial stage execution:
/// `TTFT_hybrid = max(T_comp_gpu, T_mem_gpu) + max(T_comp_cpu, T_mem_cpu) + n_ubatches * T_sync`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn estimate_prefill_hybrid(
    model: &ModelSpec,
    quant: QuantFormat,
    prompt_tokens: u32,
    kv_dtype: KvCacheDtype,
    gpu_layer_fraction: f64,
    effective_gpu_bw_bytes_per_sec: f64,
    effective_gpu_compute_flops_per_sec: f64,
    gpu_thermal_stability_ratio: Option<f64>,
    effective_cpu_bw_bytes_per_sec: f64,
    effective_cpu_compute_flops_per_sec: f64,
    cpu_thermal_stability_ratio: Option<f64>,
    config: &CalibrationConfig,
) -> PrefillEstimate {
    if !gpu_layer_fraction.is_finite() {
        return PrefillEstimate {
            ttft_seconds: None,
            prefill_tps: 0.0,
            compute_time_seconds: 0.0,
            memory_time_seconds: 0.0,
            tau_applied: resolve_prefill_tau(prompt_tokens, gpu_thermal_stability_ratio, config),
            regime: RooflineRegime::Unrunnable,
        };
    }
    let alpha = gpu_layer_fraction.clamp(0.0, 1.0);

    if alpha <= 0.0 {
        return estimate_prefill_single_device(
            model,
            quant,
            prompt_tokens,
            kv_dtype,
            effective_cpu_bw_bytes_per_sec,
            effective_cpu_compute_flops_per_sec,
            cpu_thermal_stability_ratio,
            config,
        );
    }
    if alpha >= 1.0 {
        return estimate_prefill_single_device(
            model,
            quant,
            prompt_tokens,
            kv_dtype,
            effective_gpu_bw_bytes_per_sec,
            effective_gpu_compute_flops_per_sec,
            gpu_thermal_stability_ratio,
            config,
        );
    }

    let tau_gpu = resolve_prefill_tau(prompt_tokens, gpu_thermal_stability_ratio, config);
    let tau_cpu = resolve_prefill_tau(prompt_tokens, cpu_thermal_stability_ratio, config);
    if prompt_tokens == 0 {
        return PrefillEstimate {
            ttft_seconds: Some(0.0),
            prefill_tps: 0.0,
            compute_time_seconds: 0.0,
            memory_time_seconds: 0.0,
            tau_applied: tau_gpu,
            regime: RooflineRegime::HybridSerial,
        };
    }

    let bw_gpu = sanitize_non_neg(effective_gpu_bw_bytes_per_sec);
    let c_gpu = sanitize_non_neg(effective_gpu_compute_flops_per_sec);
    let bw_cpu = sanitize_non_neg(effective_cpu_bw_bytes_per_sec);
    let c_cpu = sanitize_non_neg(effective_cpu_compute_flops_per_sec);
    if model.effective_active_params_b() == 0.0
        || bw_gpu == 0.0
        || c_gpu == 0.0
        || bw_cpu == 0.0
        || c_cpu == 0.0
    {
        return PrefillEstimate {
            ttft_seconds: None,
            prefill_tps: 0.0,
            compute_time_seconds: 0.0,
            memory_time_seconds: 0.0,
            tau_applied: tau_gpu,
            regime: RooflineRegime::Unrunnable,
        };
    }

    let total_flops = prefill_total_flops(model, prompt_tokens);
    let n_ubatches = prefill_ubatch_count(prompt_tokens, config.prefill_ubatch_tokens);
    let total_mem_bytes = prefill_memory_bytes_f64(
        model,
        quant,
        prompt_tokens,
        kv_dtype,
        config.prefill_ubatch_tokens,
    );
    let cpu_fraction = 1.0 - alpha;

    let t_comp_gpu = (alpha * total_flops) / (tau_gpu * c_gpu);
    let t_mem_gpu = (alpha * total_mem_bytes) / bw_gpu;
    let t_gpu = t_comp_gpu.max(t_mem_gpu);

    let t_comp_cpu = (cpu_fraction * total_flops) / (tau_cpu * c_cpu);
    let t_mem_cpu = (cpu_fraction * total_mem_bytes) / bw_cpu;
    let t_cpu = t_comp_cpu.max(t_mem_cpu);

    let t_sync = n_ubatches * config.hybrid_sync_latency_seconds();
    let ttft = t_gpu + t_cpu + t_sync;
    if !ttft.is_finite() {
        return PrefillEstimate {
            ttft_seconds: None,
            prefill_tps: 0.0,
            compute_time_seconds: 0.0,
            memory_time_seconds: 0.0,
            tau_applied: tau_gpu,
            regime: RooflineRegime::Unrunnable,
        };
    }

    let prefill_tps = if ttft > 0.0 {
        (prompt_tokens as f64) / ttft
    } else {
        0.0
    };

    PrefillEstimate {
        ttft_seconds: Some(ttft),
        prefill_tps,
        compute_time_seconds: t_comp_gpu + t_comp_cpu,
        memory_time_seconds: t_mem_gpu + t_mem_cpu + t_sync,
        tau_applied: alpha * tau_gpu + cpu_fraction * tau_cpu,
        regime: RooflineRegime::HybridSerial,
    }
}

#[inline]
pub(crate) fn sanitize_non_neg(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

#[inline]
fn sanitize_unit_positive(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value.min(1.0)
    } else {
        0.0
    }
}
