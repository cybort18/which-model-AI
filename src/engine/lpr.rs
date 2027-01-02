//! Standardized **LPR v1.0 (LLM Parameter Rating)** closed-form Roofline solver,
//! structured bottleneck diagnosis, and concrete model evaluator.
//!
//! # LPR v1.0 Baseline Specification
//! - Quantization: `Q4_K_M` (`4.87` effective file-level bpw)
//! - Context window: `4096` tokens (canonical GQA FP16 KV curve: `40.5 * sqrt(P_B)` KiB/tok)
//! - Decode KV evaluation length: `2048` tokens (average fill across the `4096`-token window)
//! - Prefill prompt length: `1024` tokens
//! - Tiers (`P_max(Tier) = min(P_mem, P_bw, P_comp)`):
//!   - **Realtime**: `>= 30 tok/s` decode, `TTFT <= 2.0 s`
//!   - **Interactive** *(primary rating)*: `>= 15 tok/s` decode, `TTFT <= 4.0 s`
//!   - **Usable**: `>= 6 tok/s` decode, `TTFT <= 10.0 s`

use crate::engine::quant::{KvCacheDtype, PARAMS_PER_BILLION, QuantFormat};
use crate::engine::roofline::{
    BYTES_PER_DECIMAL_GB, BYTES_PER_GIB, BackendKind, CalibrationConfig, ExecutionPlacement,
    MemoryRequirement, ModelSpec, OverheadProfile, PrefillEstimate, WddmSpillAssessment,
    apply_decode_launch_overhead, assess_wddm_spill_risk, canonical_kv_bytes_per_sqrt_pb,
    decode_tps_hybrid, decode_tps_moe_offload, decode_tps_single_device,
    effective_cpu_bandwidth_bytes_per_sec, effective_cpu_prefill_flops_per_sec,
    effective_gpu_bandwidth_bytes_per_sec, effective_gpu_prefill_flops_per_sec,
    estimate_memory_requirement_for_slots, estimate_prefill_hybrid, estimate_prefill_moe_offload,
    estimate_prefill_single_device, max_safe_gpu_layers, min_cpu_moe_layers, prefill_ubatch_count,
    resolve_prefill_tau, sanitize_non_neg,
};
use crate::platform::{
    DECIMAL_GIGA, GpuMemoryArchitecture, MemoryPoolAccounting, SystemBenchmarkSnapshot,
};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Canonical LPR specification version identifier.
pub const LPR_SPEC_VERSION: &str = "1.0";

/// Relative proximity threshold (`10%`) for identifying a secondary co-bottleneck.
const CO_BOTTLENECK_RATIO: f64 = 1.10;

fn default_slots() -> u32 {
    1
}

fn is_default_slots(slots: &u32) -> bool {
    *slots == 1
}

/// Standardized LPR v1.0 workload parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LprBaseline {
    pub quant: QuantFormat,
    pub context_tokens: u32,
    pub kv_dtype: KvCacheDtype,
    pub prompt_tokens: u32,
    pub decode_kv_eval_tokens: u32,
    #[serde(default = "default_slots", skip_serializing_if = "is_default_slots")]
    pub slots: u32,
}

impl Default for LprBaseline {
    fn default() -> Self {
        Self::v1_0()
    }
}

impl LprBaseline {
    /// Official LPR v1.0 baseline (`Q4_K_M`, `4096` ctx, FP16 KV, `1024`-token prompt, `2048`-token avg decode KV).
    #[must_use]
    pub const fn v1_0() -> Self {
        Self {
            quant: QuantFormat::Q4_K_M,
            context_tokens: 4096,
            kv_dtype: KvCacheDtype::F16,
            prompt_tokens: 1024,
            decode_kv_eval_tokens: 2048,
            slots: 1,
        }
    }

    /// Constructs a workload baseline for custom `(quant, context_tokens)` flags.
    /// Identical to [`Self::v1_0`] when `quant == Q4_K_M` and `context_tokens == 4096`.
    #[must_use]
    pub const fn for_workload(quant: QuantFormat, context_tokens: u32) -> Self {
        let prompt_tokens = if context_tokens < 1024 {
            context_tokens
        } else {
            1024
        };
        let half_ctx = context_tokens / 2;
        let decode_kv_eval_tokens = if prompt_tokens > half_ctx {
            prompt_tokens
        } else {
            half_ctx
        };
        Self {
            quant,
            context_tokens,
            kv_dtype: KvCacheDtype::F16,
            prompt_tokens,
            decode_kv_eval_tokens,
            slots: 1,
        }
    }

    /// Constructs a workload baseline with explicit KV cache precision and prompt prefill length.
    ///
    /// Clamps `prompt_tokens` into `[1, max(1, context_tokens)]` and keeps `decode_kv_eval_tokens`
    /// at least as large as `prompt_tokens` (`max(prompt_tokens, context_tokens / 2)`), matching
    /// [`evaluate_model`]'s decode KV fill invariant. Identical to [`Self::v1_0`] when called with
    /// `(QuantFormat::Q4_K_M, 4096, KvCacheDtype::F16, 1024)`.
    #[must_use]
    pub const fn for_workload_with_options(
        quant: QuantFormat,
        context_tokens: u32,
        kv_dtype: KvCacheDtype,
        prompt_tokens: u32,
    ) -> Self {
        if context_tokens == 0 {
            return Self {
                quant,
                context_tokens: 0,
                kv_dtype,
                prompt_tokens: 0,
                decode_kv_eval_tokens: 0,
                slots: 1,
            };
        }
        let clamped_prompt = if prompt_tokens == 0 {
            1
        } else if prompt_tokens > context_tokens {
            context_tokens
        } else {
            prompt_tokens
        };
        let half_ctx = context_tokens / 2;
        let decode_kv_eval_tokens = if clamped_prompt > half_ctx {
            clamped_prompt
        } else {
            half_ctx
        };
        Self {
            quant,
            context_tokens,
            kv_dtype,
            prompt_tokens: clamped_prompt,
            decode_kv_eval_tokens,
            slots: 1,
        }
    }

    /// Constructs a workload baseline reserving `slots` concurrent KV cache windows while keeping
    /// decode and prefill workloads strictly single-stream (`1` active request).
    #[must_use]
    pub const fn for_workload_with_slots(
        quant: QuantFormat,
        context_tokens: u32,
        kv_dtype: KvCacheDtype,
        prompt_tokens: u32,
        slots: u32,
    ) -> Self {
        let mut base =
            Self::for_workload_with_options(quant, context_tokens, kv_dtype, prompt_tokens);
        base.slots = if slots == 0 { 1 } else { slots };
        base
    }
}

/// Standardized LPR v1.0 usability / latency tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LprTier {
    /// Usable reading speed (`>= 6 tok/s`, `TTFT <= 10.0 s`).
    Usable,
    /// Primary interactive streaming rating (`>= 15 tok/s`, `TTFT <= 4.0 s`).
    Interactive,
    /// Realtime coding / reasoning speed (`>= 30 tok/s`, `TTFT <= 2.0 s`).
    Realtime,
}

/// Minimum decode throughput and maximum TTFT thresholds defining an [`LprTier`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TierThreshold {
    pub tier: LprTier,
    pub min_decode_tps: f64,
    pub max_ttft_seconds: f64,
}

impl LprTier {
    /// Returns the standardized LPR v1.0 threshold for this tier.
    #[must_use]
    pub const fn threshold(self) -> TierThreshold {
        match self {
            Self::Realtime => TierThreshold {
                tier: Self::Realtime,
                min_decode_tps: 30.0,
                max_ttft_seconds: 2.0,
            },
            Self::Interactive => TierThreshold {
                tier: Self::Interactive,
                min_decode_tps: 15.0,
                max_ttft_seconds: 4.0,
            },
            Self::Usable => TierThreshold {
                tier: Self::Usable,
                min_decode_tps: 6.0,
                max_ttft_seconds: 10.0,
            },
        }
    }

    /// Classifies a `(decode_tps, ttft_seconds)` pair into the highest achieved LPR tier.
    #[must_use]
    pub fn classify(decode_tps: f64, ttft_seconds: Option<f64>) -> Option<Self> {
        let ttft = ttft_seconds?;
        if !decode_tps.is_finite() || !ttft.is_finite() {
            return None;
        }
        for tier in [Self::Realtime, Self::Interactive, Self::Usable] {
            let t = tier.threshold();
            if decode_tps >= t.min_decode_tps && ttft <= t.max_ttft_seconds {
                return Some(tier);
            }
        }
        None
    }

    /// Human-readable label for CLI/JSON reporting.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Realtime => "Realtime",
            Self::Interactive => "Interactive",
            Self::Usable => "Usable",
        }
    }
}

impl fmt::Display for LprTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Grounded UX decode-speed classification based on Brysbaert (2019) human silent reading speed
/// (~5.3 tok/s) and MLPerf Inference p99 latency tiers (`docs/research_models_and_math.md` §1.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UxSpeedRating {
    /// `>= 25 tok/s`: Instant feel; ideal for coding and chain-of-thought reasoning.
    Fast,
    /// `10..25 tok/s`: Smooth interactive streaming (2x–5x faster than human reading speed).
    Smooth,
    /// `4..10 tok/s`: Usable reading speed (~238–260 wpm silent reading pace).
    Usable,
    /// `< 4 tok/s`: Slower than human silent reading speed; lags noticeably.
    Slow,
    /// Does not fit in available memory or hardware cannot execute.
    Unrunnable,
}

impl UxSpeedRating {
    /// Classifies decode `tok/s` into a grounded [`UxSpeedRating`].
    #[must_use]
    pub fn from_decode_tps(tps: f64, fits: bool) -> Self {
        if !fits || !tps.is_finite() || tps <= 0.0 {
            Self::Unrunnable
        } else if tps >= 25.0 {
            Self::Fast
        } else if tps >= 10.0 {
            Self::Smooth
        } else if tps >= 4.0 {
            Self::Usable
        } else {
            Self::Slow
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "Fast",
            Self::Smooth => "Smooth",
            Self::Usable => "Usable",
            Self::Slow => "Slow",
            Self::Unrunnable => "Unrunnable",
        }
    }
}

/// Physical constraint limiting maximum runnable LLM parameter count `P_max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Bottleneck {
    /// Bound by usable VRAM (dGPU), UMA GPU budget (iGPU), or host RAM (CPU).
    MemoryCapacity,
    /// Bound by sustained memory bandwidth (`eta_bw * BW_meas`) during autoregressive decode.
    MemoryBandwidth,
    /// Bound by prefill compute throughput (`tau * C_eff`) to stay within `TTFT <= T_max`.
    PrefillCompute,
    /// Hardware cannot satisfy even minimal runtime requirements (`P_max == 0`).
    InsufficientHardware,
}

impl Bottleneck {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MemoryCapacity => "Memory Capacity",
            Self::MemoryBandwidth => "Memory Bandwidth",
            Self::PrefillCompute => "Prefill Compute",
            Self::InsufficientHardware => "Insufficient Hardware",
        }
    }
}

impl fmt::Display for Bottleneck {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Structured bottleneck analysis explaining which ceiling binds `P_max` and how close the next
/// ceiling sits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BottleneckDiagnosis {
    /// Primary binding constraint.
    pub primary: Bottleneck,
    /// Secondary co-bottleneck if within 10% of the primary ceiling.
    pub co_bottleneck: Option<Bottleneck>,
    /// Memory-capacity parameter ceiling `P_mem` in billions.
    pub p_mem_b: f64,
    /// Decode-bandwidth parameter ceiling `P_bw` in billions.
    pub p_bw_b: f64,
    /// Prefill-compute parameter ceiling `P_comp` in billions (`None` only when `prompt_tokens == 0`).
    pub p_comp_b: Option<f64>,
    /// Ratio of the second-tightest ceiling to the binding ceiling (`>= 1.0`, `None` when unrunnable).
    pub headroom_ratio: Option<f64>,
    /// Concise human-readable diagnostic summary.
    pub summary: String,
}

/// Solved LPR ceiling for a single [`LprTier`] on a single execution path.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LprTierRating {
    pub tier: LprTier,
    /// Maximum runnable dense parameter count in billions: `min(P_mem, P_bw, P_comp)`.
    /// Always finite and `>= 0.0`.
    pub max_params_b: f64,
    /// Memory capacity ceiling `P_mem` in billions.
    pub p_mem_b: f64,
    /// Decode bandwidth ceiling `P_bw` in billions.
    pub p_bw_b: f64,
    /// Prefill compute ceiling `P_comp` in billions (`None` only when `prompt_tokens == 0`).
    pub p_comp_b: Option<f64>,
    /// Structured bottleneck breakdown.
    pub diagnosis: BottleneckDiagnosis,
}

impl LprTierRating {
    /// Returns `p_comp_b` or `f64::INFINITY` when prefill prompt length is `0`.
    #[must_use]
    pub fn p_comp_b_or_inf(&self) -> f64 {
        self.p_comp_b.unwrap_or(f64::INFINITY)
    }
}

/// Full LPR v1.0 evaluation for a single execution backend (e.g., dGPU, UMA iGPU, or CPU-only).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathLprEvaluation {
    pub backend: BackendKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_id: Option<String>,
    pub device_name: String,
    pub usable_memory_bytes: u64,
    pub effective_bandwidth_gb_s: f64,
    pub effective_prefill_gflops: f64,
    pub realtime: LprTierRating,
    /// Primary standardized rating (`>= 15 tok/s`, `TTFT <= 4.0 s`).
    pub interactive: LprTierRating,
    pub usable: LprTierRating,
}

/// Complete system-level LPR v1.0 report across all available execution paths.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LprReport {
    pub spec_version: String,
    pub baseline: LprBaseline,
    pub memory_accounting: MemoryPoolAccounting,
    /// Best-performing execution path ranked by primary **Interactive** LPR (tie-broken by
    /// Realtime, then Usable).
    pub primary_path: PathLprEvaluation,
    /// Remaining evaluated execution paths (e.g., CPU-only alongside dGPU, or legacy Vega iGPU
    /// when host CPU outperforms it).
    pub alternative_paths: Vec<PathLprEvaluation>,
}

impl LprReport {
    /// Serializes this LPR report to compact JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Serializes this LPR report to human-readable pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Numerically stable positive root `x >= 0` of `a * x^2 + b * x = rhs` (`a > 0`, `b >= 0`).
///
/// Uses the cancellation-free form `x = 2 * rhs / (b + sqrt(b^2 + 4 * a * rhs))`.
#[must_use]
pub fn solve_positive_quadratic(a: f64, b: f64, rhs: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !rhs.is_finite() || a <= 0.0 || rhs <= 0.0 {
        return 0.0;
    }
    let b_pos = b.max(0.0);
    let disc = b_pos * b_pos + 4.0 * a * rhs;
    if !disc.is_finite() {
        // Overflow-safe rescaling for huge synthetic inputs.
        let scale = a.max(b_pos).max(rhs);
        let a_s = a / scale;
        let b_s = b_pos / scale;
        let r_s = rhs / scale;
        let d_s = b_s * b_s + 4.0 * a_s * r_s;
        if !d_s.is_finite() || d_s < 0.0 {
            return 0.0;
        }
        let denom = b_s + d_s.sqrt();
        return if denom > 0.0 {
            (2.0 * r_s) / denom
        } else {
            0.0
        };
    }
    let denom = b_pos + disc.sqrt();
    if denom > 0.0 && denom.is_finite() {
        let x = (2.0 * rhs) / denom;
        if x.is_finite() && x > 0.0 { x } else { 0.0 }
    } else {
        0.0
    }
}

/// Exact closed-form memory ceiling `P_mem` (in decimal billions) satisfying:
/// `M_weights(P_B) + M_KV_canonical(P_B, context_tokens) + M_overhead(P_B) <= usable_memory_bytes`.
#[must_use]
pub fn solve_p_mem_billions(
    usable_memory_bytes: u64,
    quant: QuantFormat,
    context_tokens: u32,
    kv_dtype: KvCacheDtype,
    overhead_profile: OverheadProfile,
) -> f64 {
    solve_p_mem_billions_for_slots(
        usable_memory_bytes,
        quant,
        context_tokens,
        kv_dtype,
        1,
        overhead_profile,
    )
}

/// Exact closed-form memory ceiling `P_mem` (in decimal billions) reserving `slots` concurrent
/// canonical KV cache windows (`M_KV_total = slots * M_KV_canonical(P_B, context_tokens)`).
#[must_use]
pub fn solve_p_mem_billions_for_slots(
    usable_memory_bytes: u64,
    quant: QuantFormat,
    context_tokens: u32,
    kv_dtype: KvCacheDtype,
    slots: u32,
    overhead_profile: OverheadProfile,
) -> f64 {
    if usable_memory_bytes == 0 {
        return 0.0;
    }

    let usable = usable_memory_bytes as f64;
    let a = quant.effective_bytes_per_param() * PARAMS_PER_BILLION;
    let b = canonical_kv_bytes_per_sqrt_pb(context_tokens, kv_dtype) * f64::from(slots.max(1));
    let ov = overhead_profile.sanitized();

    let o_0 = ov.base_gib * BYTES_PER_GIB;
    let o_1 = ov.per_billion_gib * BYTES_PER_GIB;
    let o_min = ov.min_gib * BYTES_PER_GIB;
    let o_max = ov.max_gib * BYTES_PER_GIB;

    if usable <= o_min {
        return 0.0;
    }

    if o_1 <= 0.0 {
        let o_flat = o_0.clamp(o_min, o_max);
        let x = solve_positive_quadratic(a, b, usable - o_flat);
        return x * x;
    }

    // `M_overhead(P)` is piecewise linear and monotonically non-decreasing across 3 segments:
    // [0, p_lo]: constant `o_min`; [p_lo, p_hi]: `o_0 + o_1 * P`; [p_hi, inf): constant `o_max`.
    let p_lo = ((o_min - o_0) / o_1).max(0.0);
    let p_hi = ((o_max - o_0) / o_1).max(p_lo);

    let m_at_lo = a * p_lo + b * p_lo.sqrt() + o_min;
    let m_at_hi = a * p_hi + b * p_hi.sqrt() + o_max;

    let x = if usable <= m_at_lo {
        solve_positive_quadratic(a, b, usable - o_min)
    } else if usable <= m_at_hi {
        solve_positive_quadratic(a + o_1, b, usable - o_0)
    } else {
        solve_positive_quadratic(a, b, usable - o_max)
    };

    let p = x * x;
    if p.is_finite() && p > 0.0 { p } else { 0.0 }
}

/// Exact closed-form decode-bandwidth ceiling `P_bw` (in decimal billions) satisfying:
/// `decode_tps(P_B) >= min_decode_tps` under both memory-bandwidth and decode-compute rooflines.
#[must_use]
pub fn solve_p_bw_billions(
    effective_bw_bytes_per_sec: f64,
    effective_compute_flops_per_sec: f64,
    quant: QuantFormat,
    decode_kv_eval_tokens: u32,
    kv_dtype: KvCacheDtype,
    min_decode_tps: f64,
) -> f64 {
    let bw = sanitize_non_neg(effective_bw_bytes_per_sec);
    let comp = sanitize_non_neg(effective_compute_flops_per_sec);
    let target_tps = sanitize_non_neg(min_decode_tps);
    if bw == 0.0 || comp == 0.0 || target_tps == 0.0 {
        return 0.0;
    }

    let bw_budget_bytes = bw / target_tps;
    let a = quant.effective_bytes_per_param() * PARAMS_PER_BILLION;
    let b = canonical_kv_bytes_per_sqrt_pb(decode_kv_eval_tokens, kv_dtype);
    let x = solve_positive_quadratic(a, b, bw_budget_bytes);
    let p_bw_mem = x * x;
    let p_bw_comp = comp / (2.0 * PARAMS_PER_BILLION * target_tps);

    let p = p_bw_mem.min(p_bw_comp);
    if p.is_finite() && p > 0.0 { p } else { 0.0 }
}

/// Exact closed-form Roofline prefill ceiling `P_comp` (in decimal billions) satisfying:
/// `max(T_compute(P_B), T_memory(P_B)) <= max_ttft_seconds`.
///
/// Returns `None` only when `prompt_tokens == 0` (prefill is unconstrained).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn solve_p_comp_billions(
    effective_bw_bytes_per_sec: f64,
    effective_compute_flops_per_sec: f64,
    tau_applied: f64,
    quant: QuantFormat,
    prompt_tokens: u32,
    kv_dtype: KvCacheDtype,
    ubatch_tokens: u32,
    max_ttft_seconds: f64,
) -> Option<f64> {
    if prompt_tokens == 0 {
        return None;
    }

    let bw = sanitize_non_neg(effective_bw_bytes_per_sec);
    let comp = sanitize_non_neg(effective_compute_flops_per_sec);
    let tau = sanitize_non_neg(tau_applied);
    let t_max = sanitize_non_neg(max_ttft_seconds);
    if bw == 0.0 || comp == 0.0 || tau == 0.0 || t_max == 0.0 {
        return Some(0.0);
    }

    // 1. Compute roofline: `2 * P_B * 1e9 * S_prompt / (tau * C_eff) <= T_max`
    let p_flops = (tau * comp * t_max) / (2.0 * PARAMS_PER_BILLION * (prompt_tokens as f64));

    // 2. Memory roofline during prefill: `(n_ubatches * a * P_B + b_prompt * sqrt(P_B)) / BW_eff <= T_max`
    let n_ubatches = prefill_ubatch_count(prompt_tokens, ubatch_tokens);
    let a = n_ubatches * quant.effective_bytes_per_param() * PARAMS_PER_BILLION;
    let b = canonical_kv_bytes_per_sqrt_pb(prompt_tokens, kv_dtype);
    let x_mem = solve_positive_quadratic(a, b, bw * t_max);
    let p_mem = x_mem * x_mem;

    let p = p_flops.min(p_mem);
    Some(if p.is_finite() && p > 0.0 { p } else { 0.0 })
}

/// Evaluates a single [`LprTier`] for an execution path described by its usable memory, effective
/// bandwidth, effective prefill compute, and overhead profile.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_tier(
    tier: LprTier,
    usable_memory_bytes: u64,
    effective_bw_bytes_per_sec: f64,
    effective_compute_flops_per_sec: f64,
    thermal_stability_ratio: Option<f64>,
    backend: BackendKind,
    baseline: LprBaseline,
    config: &CalibrationConfig,
) -> LprTierRating {
    let threshold = tier.threshold();
    let overhead_profile = config.overhead_profile_for(backend);
    let tau = resolve_prefill_tau(baseline.prompt_tokens, thermal_stability_ratio, config);

    let p_mem_b = solve_p_mem_billions_for_slots(
        usable_memory_bytes,
        baseline.quant,
        baseline.context_tokens,
        baseline.kv_dtype,
        baseline.slots,
        overhead_profile,
    );
    let launch_s = config.decode_launch_overhead_seconds();
    let launch_blocked = launch_s > 0.0
        && threshold.min_decode_tps > 0.0
        && (1.0 / threshold.min_decode_tps) <= launch_s;
    let effective_min_tps = if launch_s > 0.0 && threshold.min_decode_tps > 0.0 {
        if launch_blocked {
            f64::INFINITY
        } else {
            1.0 / ((1.0 / threshold.min_decode_tps) - launch_s)
        }
    } else {
        threshold.min_decode_tps
    };
    let p_bw_b = if effective_min_tps.is_finite() {
        solve_p_bw_billions(
            effective_bw_bytes_per_sec,
            effective_compute_flops_per_sec,
            baseline.quant,
            baseline.decode_kv_eval_tokens.min(baseline.context_tokens),
            baseline.kv_dtype,
            effective_min_tps,
        )
    } else {
        0.0
    };
    let p_comp_b = solve_p_comp_billions(
        effective_bw_bytes_per_sec,
        effective_compute_flops_per_sec,
        tau,
        baseline.quant,
        baseline.prompt_tokens,
        baseline.kv_dtype,
        config.prefill_ubatch_tokens,
        threshold.max_ttft_seconds,
    );

    let max_params_b = match p_comp_b {
        Some(p_c) => p_mem_b.min(p_bw_b).min(p_c),
        None => p_mem_b.min(p_bw_b),
    };
    let max_params_b = sanitize_non_neg(max_params_b);

    let diagnosis = diagnose_bottleneck(
        backend,
        tier,
        p_mem_b,
        p_bw_b,
        p_comp_b,
        max_params_b,
        launch_blocked,
    );

    LprTierRating {
        tier,
        max_params_b,
        p_mem_b,
        p_bw_b,
        p_comp_b,
        diagnosis,
    }
}

fn diagnose_bottleneck(
    backend: BackendKind,
    tier: LprTier,
    p_mem_b: f64,
    p_bw_b: f64,
    p_comp_b: Option<f64>,
    max_params_b: f64,
    launch_blocked: bool,
) -> BottleneckDiagnosis {
    if max_params_b <= 0.0 {
        let mut reasons = Vec::new();
        if p_mem_b <= 0.0 {
            reasons.push("insufficient usable memory for runtime overhead");
        }
        if p_bw_b <= 0.0 {
            if launch_blocked {
                reasons
                    .push("configured decode_launch_overhead_ms exceeds tier token period budget");
            } else {
                reasons.push("zero effective memory bandwidth or decode compute");
            }
        }
        if matches!(p_comp_b, Some(v) if v <= 0.0) {
            reasons.push("zero effective prefill compute");
        }
        let reason_str = if reasons.is_empty() {
            "insufficient hardware telemetry".to_owned()
        } else {
            reasons.join("; ")
        };
        return BottleneckDiagnosis {
            primary: Bottleneck::InsufficientHardware,
            co_bottleneck: None,
            p_mem_b,
            p_bw_b,
            p_comp_b,
            headroom_ratio: None,
            summary: format!("{} tier unrunnable: {reason_str}.", tier.as_str()),
        };
    }

    let mut ceilings = vec![
        (Bottleneck::MemoryCapacity, p_mem_b),
        (Bottleneck::MemoryBandwidth, p_bw_b),
    ];
    if let Some(p_c) = p_comp_b {
        ceilings.push((Bottleneck::PrefillCompute, p_c));
    }
    ceilings.sort_by(|a, b| a.1.total_cmp(&b.1));

    let (primary, primary_val) = ceilings[0];
    let second = ceilings.get(1).copied();
    let headroom_ratio = second.map(|(_, v)| v / primary_val);
    let co_bottleneck = second.and_then(|(kind, v)| {
        if v <= primary_val * CO_BOTTLENECK_RATIO {
            Some(kind)
        } else {
            None
        }
    });

    let mem_label = match backend {
        BackendKind::DiscreteGpu => "local VRAM",
        BackendKind::UnifiedUmaGpu => "UMA GPU memory budget",
        BackendKind::CpuOnly => "system RAM",
    };

    let summary = match (primary, co_bottleneck) {
        (Bottleneck::MemoryCapacity, Some(co)) => format!(
            "{} tier capped at {:.1}B by {mem_label} (co-bound with {}).",
            tier.as_str(),
            max_params_b,
            co.as_str().to_lowercase()
        ),
        (Bottleneck::MemoryCapacity, None) => format!(
            "{} tier capped at {:.1}B by {mem_label} (bandwidth supports {:.1}B).",
            tier.as_str(),
            max_params_b,
            p_bw_b
        ),
        (Bottleneck::MemoryBandwidth, Some(co)) => format!(
            "{} tier capped at {:.1}B by memory bandwidth (co-bound with {}).",
            tier.as_str(),
            max_params_b,
            co.as_str().to_lowercase()
        ),
        (Bottleneck::MemoryBandwidth, None) => format!(
            "{} tier capped at {:.1}B by memory bandwidth ({mem_label} fits {:.1}B).",
            tier.as_str(),
            max_params_b,
            p_mem_b
        ),
        (Bottleneck::PrefillCompute, Some(co)) => format!(
            "{} tier capped at {:.1}B by prompt prefill compute (co-bound with {}).",
            tier.as_str(),
            max_params_b,
            co.as_str().to_lowercase()
        ),
        (Bottleneck::PrefillCompute, None) => format!(
            "{} tier capped at {:.1}B by prompt prefill compute (bandwidth supports {:.1}B, {mem_label} fits {:.1}B).",
            tier.as_str(),
            max_params_b,
            p_bw_b,
            p_mem_b
        ),
        (Bottleneck::InsufficientHardware, _) => {
            format!(
                "{} tier unrunnable due to insufficient hardware.",
                tier.as_str()
            )
        }
    };

    BottleneckDiagnosis {
        primary,
        co_bottleneck,
        p_mem_b,
        p_bw_b,
        p_comp_b,
        headroom_ratio,
        summary,
    }
}

/// Evaluates all three LPR v1.0 tiers on a single execution path.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_path_lpr(
    backend: BackendKind,
    device_name: String,
    usable_memory_bytes: u64,
    effective_bw_bytes_per_sec: f64,
    effective_compute_flops_per_sec: f64,
    thermal_stability_ratio: Option<f64>,
    baseline: LprBaseline,
    config: &CalibrationConfig,
) -> PathLprEvaluation {
    let realtime = evaluate_tier(
        LprTier::Realtime,
        usable_memory_bytes,
        effective_bw_bytes_per_sec,
        effective_compute_flops_per_sec,
        thermal_stability_ratio,
        backend,
        baseline,
        config,
    );
    let interactive = evaluate_tier(
        LprTier::Interactive,
        usable_memory_bytes,
        effective_bw_bytes_per_sec,
        effective_compute_flops_per_sec,
        thermal_stability_ratio,
        backend,
        baseline,
        config,
    );
    let usable = evaluate_tier(
        LprTier::Usable,
        usable_memory_bytes,
        effective_bw_bytes_per_sec,
        effective_compute_flops_per_sec,
        thermal_stability_ratio,
        backend,
        baseline,
        config,
    );

    PathLprEvaluation {
        backend,
        adapter_id: None,
        device_name,
        usable_memory_bytes,
        effective_bandwidth_gb_s: sanitize_non_neg(effective_bw_bytes_per_sec)
            / BYTES_PER_DECIMAL_GB,
        effective_prefill_gflops: sanitize_non_neg(effective_compute_flops_per_sec) / DECIMAL_GIGA,
        realtime,
        interactive,
        usable,
    }
}

fn resolve_benchmarked_gpu_index(
    snapshot: &SystemBenchmarkSnapshot,
    gpu_index: Option<usize>,
) -> Option<usize> {
    match gpu_index {
        Some(idx) => snapshot
            .hardware
            .gpus
            .get(idx)
            .filter(|gpu| snapshot.gpu_bench_for(&gpu.id).is_some())
            .map(|_| idx),
        None => snapshot.preferred_benchmarked_gpu().map(|(idx, _, _)| idx),
    }
}

/// Evaluates the complete LPR v1.0 report for a benchmarked machine.
///
/// Automatically evaluates the selected GPU (if benchmarked) AND the CPU-only execution path,
/// ranking them by primary **Interactive** LPR (tie-broken by Realtime, then Usable). On
/// integrated/UMA APUs (such as AMD Ryzen 3 5300U Vega 6), this transparently compares integrated
/// GPU vs CPU execution while preserving both paths in the report.
#[must_use]
pub fn evaluate_system_lpr(
    snapshot: &SystemBenchmarkSnapshot,
    gpu_index: Option<usize>,
    baseline: LprBaseline,
    config: &CalibrationConfig,
) -> LprReport {
    let active_gpu_idx = resolve_benchmarked_gpu_index(snapshot, gpu_index);
    let memory_accounting = snapshot.hardware.memory_accounting(active_gpu_idx);

    let cpu_bw_eff = effective_cpu_bandwidth_bytes_per_sec(&snapshot.cpu_bench, config);
    let cpu_comp_eff = effective_cpu_prefill_flops_per_sec(&snapshot.cpu_bench, config);
    let cpu_path = evaluate_path_lpr(
        BackendKind::CpuOnly,
        snapshot.hardware.cpu.brand.clone(),
        memory_accounting.cpu_usable_ram_bytes,
        cpu_bw_eff,
        cpu_comp_eff,
        snapshot.cpu_bench.thermal_stability_ratio,
        baseline,
        config,
    );

    let mut paths = Vec::new();
    if snapshot.gpu_benches.len() > 1 {
        for (idx, gpu) in snapshot.hardware.gpus.iter().enumerate() {
            if let Some(gpu_bench) = snapshot.gpu_bench_for(&gpu.id) {
                let gpu_acc = snapshot.hardware.memory_accounting(Some(idx));
                let gpu_bw_eff = effective_gpu_bandwidth_bytes_per_sec(gpu, gpu_bench, config);
                let gpu_comp_eff = effective_gpu_prefill_flops_per_sec(gpu, gpu_bench, config);
                let mut gpu_path = evaluate_path_lpr(
                    BackendKind::from(gpu.memory_arch),
                    gpu.name.clone(),
                    gpu_acc.gpu_usable_vram_bytes,
                    gpu_bw_eff,
                    gpu_comp_eff,
                    gpu_bench.thermal_stability_ratio,
                    baseline,
                    config,
                );
                gpu_path.adapter_id = Some(gpu.id.clone());
                paths.push(gpu_path);
            }
        }
    } else if let Some(idx) = active_gpu_idx
        && let Some(gpu) = snapshot.hardware.gpus.get(idx)
        && let Some(gpu_bench) = snapshot.gpu_bench_for(&gpu.id)
    {
        let gpu_bw_eff = effective_gpu_bandwidth_bytes_per_sec(gpu, gpu_bench, config);
        let gpu_comp_eff = effective_gpu_prefill_flops_per_sec(gpu, gpu_bench, config);
        let mut gpu_path = evaluate_path_lpr(
            BackendKind::from(gpu.memory_arch),
            gpu.name.clone(),
            memory_accounting.gpu_usable_vram_bytes,
            gpu_bw_eff,
            gpu_comp_eff,
            gpu_bench.thermal_stability_ratio,
            baseline,
            config,
        );
        gpu_path.adapter_id = Some(gpu.id.clone());
        paths.push(gpu_path);
    }
    paths.push(cpu_path);

    // Sort highest primary Interactive LPR first (tie-break: Realtime, Usable, prefer GPU on exact tie).
    paths.sort_by(|a, b| {
        b.interactive
            .max_params_b
            .total_cmp(&a.interactive.max_params_b)
            .then_with(|| b.realtime.max_params_b.total_cmp(&a.realtime.max_params_b))
            .then_with(|| b.usable.max_params_b.total_cmp(&a.usable.max_params_b))
            .then_with(|| {
                let a_gpu = !matches!(a.backend, BackendKind::CpuOnly);
                let b_gpu = !matches!(b.backend, BackendKind::CpuOnly);
                b_gpu.cmp(&a_gpu)
            })
    });

    let mut iter = paths.into_iter();
    let primary_path = iter.next().expect("CPU execution path is always evaluated");
    let alternative_paths: Vec<PathLprEvaluation> = iter.collect();

    LprReport {
        spec_version: LPR_SPEC_VERSION.to_owned(),
        baseline,
        memory_accounting,
        primary_path,
        alternative_paths,
    }
}

/// Complete performance & placement evaluation for a concrete open-weight LLM.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEvaluation {
    pub model_id: String,
    pub quant: QuantFormat,
    pub context_tokens: u32,
    pub prompt_tokens: u32,
    pub kv_dtype: KvCacheDtype,
    pub total_params_b: f64,
    pub active_params_b: f64,
    pub is_moe: bool,
    pub placement: ExecutionPlacement,
    pub recommended_ngl: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_ncmoe: Option<u32>,
    pub memory_requirement: MemoryRequirement,
    pub decode_tps: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tpot_ms: Option<f64>,
    pub prefill: PrefillEstimate,
    pub achieved_tier: Option<LprTier>,
    pub ux_rating: UxSpeedRating,
    pub wddm_spill: WddmSpillAssessment,
}

impl ModelEvaluation {
    /// Serializes this model evaluation to compact JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Serializes this model evaluation to human-readable pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

/// Evaluates a concrete [`ModelSpec`] on a benchmarked machine, selecting the optimal valid
/// placement (`PureVram`, `UnifiedUmaGpu`, `HybridLayerSplit`, `HybridMoeOffload`, `PureCpuRam`, or `DoesNotFit`)
/// while strictly avoiding UMA double-counting and flagging discrete VRAM overflow / WDDM spill risk.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_model(
    model_id: impl Into<String>,
    model: &ModelSpec,
    quant: QuantFormat,
    context_tokens: u32,
    prompt_tokens: u32,
    kv_eval_tokens: Option<u32>,
    kv_dtype: KvCacheDtype,
    snapshot: &SystemBenchmarkSnapshot,
    gpu_index: Option<usize>,
    config: &CalibrationConfig,
) -> ModelEvaluation {
    evaluate_model_for_slots(
        model_id,
        model,
        quant,
        context_tokens,
        prompt_tokens,
        kv_eval_tokens,
        kv_dtype,
        1,
        snapshot,
        gpu_index,
        config,
    )
}

/// Evaluates a concrete [`ModelSpec`] reserving `slots` concurrent KV cache windows while keeping
/// decode throughput, TPOT, and prefill TTFT strictly single-stream (`1` active request).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_model_for_slots(
    model_id: impl Into<String>,
    model: &ModelSpec,
    quant: QuantFormat,
    context_tokens: u32,
    prompt_tokens: u32,
    kv_eval_tokens: Option<u32>,
    kv_dtype: KvCacheDtype,
    slots: u32,
    snapshot: &SystemBenchmarkSnapshot,
    gpu_index: Option<usize>,
    config: &CalibrationConfig,
) -> ModelEvaluation {
    let model_id = model_id.into();
    let slots = slots.max(1);
    let active_gpu_idx = resolve_benchmarked_gpu_index(snapshot, gpu_index);
    let mem = snapshot.hardware.memory_accounting(active_gpu_idx);

    let effective_kv_eval = kv_eval_tokens
        .unwrap_or_else(|| prompt_tokens.max(context_tokens / 2))
        .min(context_tokens);

    let cpu_req = estimate_memory_requirement_for_slots(
        model,
        quant,
        context_tokens,
        kv_dtype,
        slots,
        BackendKind::CpuOnly,
        config,
    );
    let cpu_bw_eff = effective_cpu_bandwidth_bytes_per_sec(&snapshot.cpu_bench, config);
    let cpu_comp_eff = effective_cpu_prefill_flops_per_sec(&snapshot.cpu_bench, config);
    let cpu_fits =
        cpu_req.total_required_bytes <= mem.cpu_usable_ram_bytes && mem.cpu_usable_ram_bytes > 0;
    let launch_s = config.decode_launch_overhead_seconds();
    let cpu_tps = if cpu_fits {
        apply_decode_launch_overhead(
            decode_tps_single_device(
                model,
                quant,
                effective_kv_eval,
                kv_dtype,
                cpu_bw_eff,
                cpu_comp_eff,
            ),
            launch_s,
        )
    } else {
        0.0
    };
    let cpu_prefill = if cpu_fits {
        estimate_prefill_single_device(
            model,
            quant,
            prompt_tokens,
            kv_dtype,
            cpu_bw_eff,
            cpu_comp_eff,
            snapshot.cpu_bench.thermal_stability_ratio,
            config,
        )
    } else {
        unrunnable_prefill(
            prompt_tokens,
            snapshot.cpu_bench.thermal_stability_ratio,
            config,
        )
    };

    let active_gpu = active_gpu_idx.and_then(|idx| {
        let gpu = snapshot.hardware.gpus.get(idx)?;
        let bench = snapshot.gpu_bench_for(&gpu.id)?;
        Some((gpu, bench))
    });

    let (placement, memory_requirement, decode_tps, prefill, wddm_spill) =
        if let Some((gpu, gpu_bench)) = active_gpu {
            let gpu_backend = BackendKind::from(gpu.memory_arch);
            let gpu_req = estimate_memory_requirement_for_slots(
                model,
                quant,
                context_tokens,
                kv_dtype,
                slots,
                gpu_backend,
                config,
            );
            let gpu_bw_eff = effective_gpu_bandwidth_bytes_per_sec(gpu, gpu_bench, config);
            let gpu_comp_eff = effective_gpu_prefill_flops_per_sec(gpu, gpu_bench, config);

            let spill = assess_wddm_spill_risk(
                model,
                quant,
                effective_kv_eval,
                kv_dtype,
                &gpu_req,
                gpu.memory_arch,
                mem.gpu_usable_vram_bytes,
                mem.wddm_shared_spill_pool_bytes,
                gpu_bw_eff,
                gpu_bench.pcie_unidirectional_gb_s(),
                config,
            );

            match gpu.memory_arch {
                GpuMemoryArchitecture::Discrete => {
                    let gpu_fits_pure = gpu_req.total_required_bytes <= mem.gpu_usable_vram_bytes
                        && mem.gpu_usable_vram_bytes > 0;

                    if gpu_fits_pure {
                        let gpu_tps = apply_decode_launch_overhead(
                            decode_tps_single_device(
                                model,
                                quant,
                                effective_kv_eval,
                                kv_dtype,
                                gpu_bw_eff,
                                gpu_comp_eff,
                            ),
                            launch_s,
                        );
                        if gpu_tps > 0.0 || !cpu_fits || cpu_tps <= 0.0 {
                            let gpu_prefill = estimate_prefill_single_device(
                                model,
                                quant,
                                prompt_tokens,
                                kv_dtype,
                                gpu_bw_eff,
                                gpu_comp_eff,
                                gpu_bench.thermal_stability_ratio,
                                config,
                            );
                            (
                                ExecutionPlacement::PureVram,
                                gpu_req,
                                gpu_tps,
                                gpu_prefill,
                                spill,
                            )
                        } else {
                            (
                                ExecutionPlacement::PureCpuRam,
                                cpu_req,
                                cpu_tps,
                                cpu_prefill,
                                spill,
                            )
                        }
                    } else {
                        // Consider explicit `-ngl` Hybrid Layer-Split vs Pure CPU RAM.
                        let max_ngl =
                            max_safe_gpu_layers(model, &gpu_req, mem.gpu_usable_vram_bytes);
                        let total_units = model.total_offloadable_layers();
                        let hybrid_candidate = if max_ngl > 0 && max_ngl < total_units {
                            let alpha = (max_ngl as f64) / (total_units as f64);
                            let payload_bytes =
                                gpu_req.weights_bytes.saturating_add(gpu_req.kv_cache_bytes);
                            let cpu_slice_bytes =
                                ((1.0 - alpha) * (payload_bytes as f64)).ceil() as u64;
                            let cpu_needed =
                                cpu_slice_bytes.saturating_add(cpu_req.runtime_overhead_bytes);
                            if cpu_needed <= mem.cpu_usable_ram_bytes {
                                let tps = apply_decode_launch_overhead(
                                    decode_tps_hybrid(
                                        model,
                                        quant,
                                        effective_kv_eval,
                                        kv_dtype,
                                        alpha,
                                        gpu_bw_eff,
                                        gpu_comp_eff,
                                        cpu_bw_eff,
                                        cpu_comp_eff,
                                        config,
                                    ),
                                    launch_s,
                                );
                                let pf = estimate_prefill_hybrid(
                                    model,
                                    quant,
                                    prompt_tokens,
                                    kv_dtype,
                                    alpha,
                                    gpu_bw_eff,
                                    gpu_comp_eff,
                                    gpu_bench.thermal_stability_ratio,
                                    cpu_bw_eff,
                                    cpu_comp_eff,
                                    snapshot.cpu_bench.thermal_stability_ratio,
                                    config,
                                );
                                let combined_req = MemoryRequirement {
                                    weights_bytes: gpu_req.weights_bytes,
                                    kv_cache_bytes: gpu_req.kv_cache_bytes,
                                    runtime_overhead_bytes: gpu_req
                                        .runtime_overhead_bytes
                                        .saturating_add(cpu_req.runtime_overhead_bytes),
                                    total_required_bytes: gpu_req
                                        .total_required_bytes
                                        .saturating_add(cpu_req.runtime_overhead_bytes),
                                };
                                Some((
                                    ExecutionPlacement::HybridLayerSplit {
                                        gpu_layers: max_ngl,
                                        total_offloadable_layers: total_units,
                                    },
                                    combined_req,
                                    tps,
                                    pf,
                                ))
                            } else {
                                None
                            }
                        } else {
                            None
                        };

                        let moe_candidate =
                            min_cpu_moe_layers(model, quant, &gpu_req, mem.gpu_usable_vram_bytes)
                                .and_then(|cpu_moe_layers| {
                                    let routing = model.moe_routing?;
                                    let cpu_routed_bytes =
                                        ((cpu_moe_layers as f64 / routing.moe_layers as f64)
                                            * quant.effective_bytes_per_param()
                                            * PARAMS_PER_BILLION
                                            * routing.routed_expert_params_b)
                                            .ceil() as u64;
                                    let cpu_needed = cpu_routed_bytes
                                        .saturating_add(cpu_req.runtime_overhead_bytes);
                                    if cpu_needed > mem.cpu_usable_ram_bytes {
                                        return None;
                                    }
                                    let tps = decode_tps_moe_offload(
                                        model,
                                        quant,
                                        effective_kv_eval,
                                        kv_dtype,
                                        cpu_moe_layers,
                                        gpu_bw_eff,
                                        gpu_comp_eff,
                                        cpu_bw_eff,
                                        cpu_comp_eff,
                                        config,
                                    );
                                    let pf = estimate_prefill_moe_offload(
                                        model,
                                        quant,
                                        prompt_tokens,
                                        kv_dtype,
                                        cpu_moe_layers,
                                        gpu_bw_eff,
                                        gpu_comp_eff,
                                        gpu_bench.thermal_stability_ratio,
                                        cpu_bw_eff,
                                        cpu_comp_eff,
                                        snapshot.cpu_bench.thermal_stability_ratio,
                                        config,
                                    );
                                    let combined_req = MemoryRequirement {
                                        weights_bytes: gpu_req.weights_bytes,
                                        kv_cache_bytes: gpu_req.kv_cache_bytes,
                                        runtime_overhead_bytes: gpu_req
                                            .runtime_overhead_bytes
                                            .saturating_add(cpu_req.runtime_overhead_bytes),
                                        total_required_bytes: gpu_req
                                            .total_required_bytes
                                            .saturating_add(cpu_req.runtime_overhead_bytes),
                                    };
                                    Some((
                                        ExecutionPlacement::HybridMoeOffload {
                                            cpu_moe_layers,
                                            total_moe_layers: routing.moe_layers,
                                        },
                                        combined_req,
                                        tps,
                                        pf,
                                    ))
                                });

                        let best_candidate = [
                            hybrid_candidate,
                            moe_candidate,
                            cpu_fits.then_some((
                                ExecutionPlacement::PureCpuRam,
                                cpu_req,
                                cpu_tps,
                                cpu_prefill,
                            )),
                        ]
                        .into_iter()
                        .flatten()
                        .max_by(|a, b| a.2.total_cmp(&b.2));

                        match best_candidate {
                            Some((place, req, tps, pf)) => (place, req, tps, pf, spill),
                            None => (
                                ExecutionPlacement::DoesNotFit,
                                gpu_req,
                                0.0,
                                unrunnable_prefill(
                                    prompt_tokens,
                                    gpu_bench.thermal_stability_ratio,
                                    config,
                                ),
                                spill,
                            ),
                        }
                    }
                }
                GpuMemoryArchitecture::UnifiedUma => {
                    // Per `docs/research_models_and_math.md` §4.3 UMA Corollary:
                    // NEVER hybrid-split on UMA (shared DRAM controller -> adds sync overhead with zero extra BW).
                    // Choose the faster viable execution between UnifiedUmaGpu (`-ngl 99`) and PureCpuRam (`-ngl 0`).
                    let uma_gpu_fits = gpu_req.total_required_bytes <= mem.gpu_usable_vram_bytes
                        && mem.gpu_usable_vram_bytes > 0;
                    let uma_gpu_tps = if uma_gpu_fits {
                        apply_decode_launch_overhead(
                            decode_tps_single_device(
                                model,
                                quant,
                                effective_kv_eval,
                                kv_dtype,
                                gpu_bw_eff,
                                gpu_comp_eff,
                            ),
                            launch_s,
                        )
                    } else {
                        0.0
                    };
                    let uma_gpu_prefill = if uma_gpu_fits {
                        estimate_prefill_single_device(
                            model,
                            quant,
                            prompt_tokens,
                            kv_dtype,
                            gpu_bw_eff,
                            gpu_comp_eff,
                            gpu_bench.thermal_stability_ratio,
                            config,
                        )
                    } else {
                        unrunnable_prefill(prompt_tokens, gpu_bench.thermal_stability_ratio, config)
                    };

                    match (uma_gpu_fits, cpu_fits) {
                        (true, true) => {
                            // Prefer whichever achieves the higher LPR tier, then faster decode TPS.
                            let gpu_tier =
                                LprTier::classify(uma_gpu_tps, uma_gpu_prefill.ttft_seconds);
                            let cpu_tier = LprTier::classify(cpu_tps, cpu_prefill.ttft_seconds);
                            let pick_gpu = match (gpu_tier, cpu_tier) {
                                (Some(gt), Some(ct)) if gt != ct => gt > ct,
                                (Some(_), None) => true,
                                (None, Some(_)) => false,
                                _ => uma_gpu_tps >= cpu_tps,
                            };
                            if pick_gpu {
                                (
                                    ExecutionPlacement::UnifiedUmaGpu,
                                    gpu_req,
                                    uma_gpu_tps,
                                    uma_gpu_prefill,
                                    spill,
                                )
                            } else {
                                (
                                    ExecutionPlacement::PureCpuRam,
                                    cpu_req,
                                    cpu_tps,
                                    cpu_prefill,
                                    spill,
                                )
                            }
                        }
                        (true, false) => (
                            ExecutionPlacement::UnifiedUmaGpu,
                            gpu_req,
                            uma_gpu_tps,
                            uma_gpu_prefill,
                            spill,
                        ),
                        (false, true) => (
                            ExecutionPlacement::PureCpuRam,
                            cpu_req,
                            cpu_tps,
                            cpu_prefill,
                            spill,
                        ),
                        (false, false) => (
                            ExecutionPlacement::DoesNotFit,
                            gpu_req,
                            0.0,
                            unrunnable_prefill(
                                prompt_tokens,
                                gpu_bench.thermal_stability_ratio,
                                config,
                            ),
                            spill,
                        ),
                    }
                }
            }
        } else if cpu_fits {
            (
                ExecutionPlacement::PureCpuRam,
                cpu_req,
                cpu_tps,
                cpu_prefill,
                WddmSpillAssessment::none(0),
            )
        } else {
            (
                ExecutionPlacement::DoesNotFit,
                cpu_req,
                0.0,
                unrunnable_prefill(
                    prompt_tokens,
                    snapshot.cpu_bench.thermal_stability_ratio,
                    config,
                ),
                WddmSpillAssessment::none(0),
            )
        };

    let fits = !matches!(placement, ExecutionPlacement::DoesNotFit);
    let tpot_ms = if fits && decode_tps.is_finite() && decode_tps > 0.0 {
        Some(1_000.0 / decode_tps)
    } else {
        None
    };
    let recommended_ngl = placement.recommended_ngl(model.total_offloadable_layers());
    let recommended_ncmoe = placement.recommended_ncmoe();
    let achieved_tier = if fits {
        LprTier::classify(decode_tps, prefill.ttft_seconds)
    } else {
        None
    };
    let ux_rating = UxSpeedRating::from_decode_tps(decode_tps, fits);

    ModelEvaluation {
        model_id,
        quant,
        context_tokens,
        prompt_tokens,
        kv_dtype,
        total_params_b: model.effective_total_params_b(),
        active_params_b: model.effective_active_params_b(),
        is_moe: model.is_moe(),
        placement,
        recommended_ngl,
        recommended_ncmoe,
        memory_requirement,
        decode_tps,
        tpot_ms,
        prefill,
        achieved_tier,
        ux_rating,
        wddm_spill,
    }
}

fn unrunnable_prefill(
    prompt_tokens: u32,
    thermal_stability_ratio: Option<f64>,
    config: &CalibrationConfig,
) -> PrefillEstimate {
    PrefillEstimate {
        ttft_seconds: None,
        prefill_tps: 0.0,
        compute_time_seconds: 0.0,
        memory_time_seconds: 0.0,
        tau_applied: resolve_prefill_tau(prompt_tokens, thermal_stability_ratio, config),
        regime: crate::engine::roofline::RooflineRegime::Unrunnable,
    }
}
