//! Runtime-dispatched CPU SIMD compute micro-benchmarks (`AVX-512` -> `AVX2+FMA` -> scalar):
//! - Tiled **FP32 FMA** kernel (L1-resident, 8 independent accumulators, bounded non-denormal
//!   fixed-point recurrence) measuring burst peak and sustained thermal stability `tau`.
//! - Register-tiled **Q4/INT8 dot-product** kernel mirroring `llama.cpp`'s `Q4_K x Q8_K`
//!   (`vpmaddubsw` / `vpdpbusd`) inner loop with zero `i16` saturation (exact integer parity
//!   across AVX-512 VNNI, AVX2, and scalar!).

use super::median;
use crate::engine::roofline::clamp_tau;
use crate::platform::{CpuBenchConfig, DECIMAL_GIGA, PlatformError};
use std::hint::black_box;
use std::sync::Barrier;
use std::time::{Duration, Instant};

/// Number of `f32` lanes per FP32 tile (128 floats = 512 B = 8 AVX-512 vectors = 16 AVX2 vectors).
pub const FP32_TILE_LEN: usize = 128;
/// Inner unroll count per FP32 tile block (`FP32_TILE_LEN * 2 = 256` FLOPs per tile step; 16 steps = 4096 FLOPs).
const FP32_STEPS_PER_OUTER_ITER: u64 = 16;
/// Exact FLOPs executed by one outer iteration of [`fp32_fma_dispatch`]:
/// `FP32_STEPS_PER_OUTER_ITER * FP32_TILE_LEN * 2` = `4,096` FLOPs (1 mul + 1 add per element).
pub const FP32_FLOPS_PER_ITER: u64 = FP32_STEPS_PER_OUTER_ITER * (FP32_TILE_LEN as u64) * 2;

/// Number of elements per row in the Q4/INT8 dot-product L1 tile (must be a multiple of 128).
pub const INT8_TILE_LEN: usize = 1024;
/// Number of independent weight rows tiled against shared activation loads (mirrors `llama.cpp` MR=4 GEMM).
pub const INT8_TILE_ROWS: usize = 4;
/// Exact OPs executed by one call to [`int8_q4_dot_dispatch`] (`2 OPs/MAC` per Yuan et al. 2024):
/// `INT8_TILE_ROWS * INT8_TILE_LEN * 2` = `8,192` OPs.
pub const INT8_OPS_PER_ITER: u64 = (INT8_TILE_ROWS as u64) * (INT8_TILE_LEN as u64) * 2;

/// Runtime-selected SIMD dispatch tier for CPU compute kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdDispatch {
    Avx512Vnni,
    Avx512F,
    Avx2Fma,
    Scalar,
}

impl SimdDispatch {
    /// Detects the highest supported SIMD tier on the current CPU at runtime.
    #[must_use]
    pub fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vnni")
            {
                return Self::Avx512Vnni;
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                return Self::Avx512F;
            }
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Self::Avx2Fma;
            }
        }
        Self::Scalar
    }
}

/// Result of the CPU SIMD compute micro-benchmark.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CpuComputeBenchResult {
    /// Runtime-dispatched SIMD tier executed.
    pub dispatch: SimdDispatch,
    /// Burst peak multi-threaded FP32 FMA throughput in **GFLOPS**.
    pub fp32_burst_gflops: f64,
    /// Steady-state sustained FP32 FMA throughput in **GFLOPS**.
    pub fp32_sustained_gflops: f64,
    /// Burst peak multi-threaded Q4/INT8 dot-product throughput in **GOPS** (`2 OPs/MAC`).
    pub int8_burst_gops: f64,
    /// Thermal / power stability factor `tau = (sustained / burst).clamp(0.25, 1.0)`.
    pub thermal_tau: f64,
    /// Number of sustained FP32 timing samples recorded.
    pub sample_count: usize,
}

/// Computes thermal/power stability ratio `tau = (sustained / burst).clamp(0.25, 1.0)`.
#[must_use]
pub fn compute_thermal_tau(burst: f64, sustained: f64) -> f64 {
    if !burst.is_finite() || !sustained.is_finite() || burst <= 0.0 || sustained <= 0.0 {
        return clamp_tau(0.0);
    }
    clamp_tau(sustained / burst)
}

/// Builds deterministic 8-lane FP32 recurrence parameters (`decay` in `[0.996, 0.999]`, `bias` in
/// `[0.001, 0.004]`) whose recurrence `acc = acc * decay + bias` converges strictly to ~1.0
/// without EVER overflowing, hitting NaN/Inf, or entering slow subnormal/denormal ranges.
#[must_use]
pub fn make_fp32_tiles() -> ([f32; 8], [f32; 8]) {
    let mut decay = [0.0_f32; 8];
    let mut bias = [0.0_f32; 8];
    for i in 0..8 {
        let step = (i % 4) as f32 * 0.001;
        decay[i] = 0.999 - step; // [0.996, 0.999]
        bias[i] = 0.001 + step; // fixed point = bias / (1 - decay) == 1.0!
    }
    (decay, bias)
}

/// Builds deterministic L1-resident Q4-weight (`u8` in `0..=15`) and INT8-activation (`i8` in
/// `-64..=62`) tile buffers guaranteeing zero `i16` saturation across 4-way `vpmaddubsw` sums.
#[must_use]
pub fn make_int8_q4_tiles() -> ([[u8; INT8_TILE_LEN]; INT8_TILE_ROWS], [i8; INT8_TILE_LEN]) {
    let mut weights = [[0u8; INT8_TILE_LEN]; INT8_TILE_ROWS];
    let mut acts = [0i8; INT8_TILE_LEN];
    for j in 0..INT8_TILE_LEN {
        acts[j] = ((j * 37 + 11) % 127) as i8 - 64; // [-64, 62]
        for (r, row) in weights.iter_mut().enumerate() {
            row[j] = (((j * 17 + r * 5 + 3) % 16) as u8) & 0x0F; // [0, 15]
        }
    }
    (weights, acts)
}

/// Runs the full CPU SIMD compute suite across `threads` physical P-cores:
/// 1. Short warmup (`config.warmup_ms`) to wake turbo boost clocks.
/// 2. Burst Q4/INT8 dot-product pass (`int8_burst_gops`).
/// 3. Burst + sustained FP32 FMA sampling across `config.sustained_ms` -> `fp32_burst_gflops`,
///    `fp32_sustained_gflops`, and `thermal_tau = (sustained / burst).clamp(0.25, 1.0)`.
pub fn run_compute_benchmark<F>(
    threads: u32,
    config: &CpuBenchConfig,
    pin_worker: &F,
) -> Result<CpuComputeBenchResult, PlatformError>
where
    F: Fn(usize) + Sync,
{
    let thread_count = threads.max(1) as usize;
    let dispatch = SimdDispatch::detect();
    let sample_ms = config.compute_target_ms.clamp(25, 1_000) as f64;
    let (decay, bias) = make_fp32_tiles();
    let (weights, acts) = make_int8_q4_tiles();

    // Calibrate iteration counts per sample (~25 ms single-probe calibration across all P-cores).
    let fp32_iters_per_sample = calibrate_iters(
        thread_count,
        sample_ms,
        pin_worker,
        |iters| {
            black_box(fp32_fma_dispatch(dispatch, &decay, &bias, iters));
        },
        4_096,
    )?;
    let int8_sample_ms = (sample_ms * 0.5).clamp(25.0, 150.0);
    let int8_iters_per_sample = calibrate_iters(
        thread_count,
        int8_sample_ms,
        pin_worker,
        |iters| {
            black_box(int8_q4_dot_dispatch(dispatch, &weights, &acts, iters));
        },
        2_048,
    )?;

    let warmup_duration = Duration::from_millis(config.warmup_ms as u64);
    let sustained_duration = Duration::from_millis(config.sustained_ms as u64);
    let int8_samples_target: usize = 5;
    let min_fp32_samples: usize = if config.sustained_ms == 0 { 2 } else { 4 };

    let barrier = Barrier::new(thread_count);
    // Shared stop flag driven by thread 0 at barrier synchronization points.
    let stop_flag = std::sync::atomic::AtomicBool::new(false);

    // Run warmup -> burst INT8 -> burst/sustained FP32 inside a single pinned thread pool so
    // core clocks and affinity remain continuous throughout the entire measurement window.
    // Every worker records `(t_start, t_end)` around each pass so pass durations equal true
    // wall-clock `max_end - min_start`, immune to Windows barrier wake-skew.
    let (all_int8_spans, all_fp32_spans) = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(thread_count);
        let warmup_chunk_iters = (fp32_iters_per_sample / 4).max(256);

        for tid in 0..thread_count {
            let barrier = &barrier;
            let stop_flag = &stop_flag;
            let decay_ref = &decay;
            let bias_ref = &bias;
            let weights_ref = &weights;
            let acts_ref = &acts;

            handles.push(scope.spawn(move || {
                pin_worker(tid);

                // Phase 1: Warmup to reach turbo boost clocks.
                // Two barriers per iteration guarantee `tid == 0` can never enter iteration `k+1`
                // and mutate `stop_flag` before every worker has read `stop_flag` for iteration `k`.
                if !warmup_duration.is_zero() {
                    let warm_start = Instant::now();
                    loop {
                        barrier.wait();
                        black_box(fp32_fma_dispatch(
                            dispatch,
                            decay_ref,
                            bias_ref,
                            warmup_chunk_iters,
                        ));
                        if tid == 0 && warm_start.elapsed() >= warmup_duration {
                            stop_flag.store(true, std::sync::atomic::Ordering::Release);
                        }
                        barrier.wait();
                        if stop_flag.load(std::sync::atomic::Ordering::Acquire) {
                            break;
                        }
                    }
                    barrier.wait();
                    if tid == 0 {
                        stop_flag.store(false, std::sync::atomic::Ordering::Release);
                    }
                    barrier.wait();
                }

                // Phase 2: Burst Q4/INT8 dot-product samples.
                let mut local_int8_spans = Vec::with_capacity(int8_samples_target);
                for _ in 0..int8_samples_target {
                    barrier.wait();
                    let t_start = Instant::now();
                    let sum = int8_q4_dot_dispatch(
                        dispatch,
                        weights_ref,
                        acts_ref,
                        int8_iters_per_sample,
                    );
                    black_box(sum);
                    let t_end = Instant::now();
                    barrier.wait();
                    local_int8_spans.push((t_start, t_end));
                }

                // Phase 3: Burst + sustained FP32 FMA sampling window for `thermal_tau`.
                let mut local_fp32_spans = Vec::new();
                let sustained_start = Instant::now();
                let mut sample_idx = 0usize;
                barrier.wait();

                loop {
                    barrier.wait();
                    let t_start = Instant::now();
                    let acc =
                        fp32_fma_dispatch(dispatch, decay_ref, bias_ref, fp32_iters_per_sample);
                    black_box(acc);
                    let t_end = Instant::now();
                    barrier.wait();
                    local_fp32_spans.push((t_start, t_end));
                    sample_idx += 1;
                    if tid == 0
                        && sample_idx >= min_fp32_samples
                        && sustained_start.elapsed() >= sustained_duration
                    {
                        stop_flag.store(true, std::sync::atomic::Ordering::Release);
                    }
                    barrier.wait();
                    if stop_flag.load(std::sync::atomic::Ordering::Acquire) {
                        break;
                    }
                }

                (local_int8_spans, local_fp32_spans)
            }));
        }

        let mut i8_threads = Vec::with_capacity(thread_count);
        let mut f32_threads = Vec::with_capacity(thread_count);
        for h in handles {
            if let Ok((i8_v, f32_v)) = h.join() {
                i8_threads.push(i8_v);
                f32_threads.push(f32_v);
            }
        }
        (i8_threads, f32_threads)
    });

    if all_int8_spans.len() != thread_count || all_fp32_spans.len() != thread_count {
        return Err(PlatformError::BenchmarkFailed(
            "CPU compute worker thread failed to complete".to_owned(),
        ));
    }

    let int8_ops_total =
        (thread_count as f64) * (int8_iters_per_sample as f64) * (INT8_OPS_PER_ITER as f64);
    let int8_samples: Vec<f64> =
        crate::bench::cpu_stream::aggregate_pass_wall_secs(&all_int8_spans)
            .into_iter()
            .filter(|&dt| dt > 0.0)
            .map(|dt| int8_ops_total / (dt * DECIMAL_GIGA))
            .collect();

    let fp32_flops_total =
        (thread_count as f64) * (fp32_iters_per_sample as f64) * (FP32_FLOPS_PER_ITER as f64);
    let fp32_samples: Vec<f64> =
        crate::bench::cpu_stream::aggregate_pass_wall_secs(&all_fp32_spans)
            .into_iter()
            .filter(|&dt| dt > 0.0)
            .map(|dt| fp32_flops_total / (dt * DECIMAL_GIGA))
            .collect();

    if fp32_samples.is_empty() || int8_samples.is_empty() {
        return Err(PlatformError::BenchmarkFailed(
            "CPU compute benchmark produced zero timing samples".to_owned(),
        ));
    }

    let fp32_burst_gflops = fp32_samples.iter().copied().fold(0.0_f64, f64::max);

    // Steady-state sustained throughput = median of the second half of samples.
    let half_start = fp32_samples.len() / 2;
    let fp32_sustained_gflops = median(&fp32_samples[half_start..]);
    let thermal_tau = compute_thermal_tau(fp32_burst_gflops, fp32_sustained_gflops);

    let int8_burst_gops = int8_samples.iter().copied().fold(0.0_f64, f64::max);

    Ok(CpuComputeBenchResult {
        dispatch,
        fp32_burst_gflops,
        fp32_sustained_gflops,
        int8_burst_gops,
        thermal_tau,
        sample_count: fp32_samples.len(),
    })
}

fn calibrate_iters<P, K>(
    thread_count: usize,
    target_ms: f64,
    pin_worker: &P,
    kernel: K,
    initial_iters: u64,
) -> Result<u64, PlatformError>
where
    P: Fn(usize) + Sync,
    K: Fn(u64) + Sync,
{
    let mut iters = initial_iters.max(64);
    let barrier = Barrier::new(thread_count);

    for _ in 0..4 {
        let spans: Vec<(Instant, Instant)> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(thread_count);
            for tid in 0..thread_count {
                let barrier = &barrier;
                let kernel = &kernel;
                handles.push(scope.spawn(move || {
                    pin_worker(tid);
                    barrier.wait();
                    let t_start = Instant::now();
                    kernel(iters);
                    let t_end = Instant::now();
                    barrier.wait();
                    (t_start, t_end)
                }));
            }
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        if spans.len() != thread_count {
            return Err(PlatformError::BenchmarkFailed(
                "CPU compute calibration worker thread failed to complete".to_owned(),
            ));
        }
        let dt_ms = if let (Some(min_start), Some(max_end)) = (
            spans.iter().map(|&(s, _)| s).min(),
            spans.iter().map(|&(_, e)| e).max(),
        ) {
            max_end.saturating_duration_since(min_start).as_secs_f64() * 1_000.0
        } else {
            1.0
        };

        if dt_ms >= 10.0 {
            let scaled = ((iters as f64) * (target_ms / dt_ms)).round() as u64;
            return Ok(scaled.clamp(256, 50_000_000));
        }
        iters = iters.saturating_mul(4).min(50_000_000);
    }

    Ok(iters)
}

// ============================================================================
// FP32 FMA Kernels (AVX-512F -> AVX2+FMA -> Scalar)
// ============================================================================

/// Executes `iters` outer iterations (`iters * FP32_FLOPS_PER_ITER` FLOPs) using `dispatch`.
#[must_use]
pub fn fp32_fma_dispatch(
    dispatch: SimdDispatch,
    decay: &[f32; 8],
    bias: &[f32; 8],
    iters: u64,
) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match dispatch {
        SimdDispatch::Avx512Vnni | SimdDispatch::Avx512F => {
            if std::arch::is_x86_feature_detected!("avx512f") {
                // SAFETY: AVX-512F feature verified dynamically.
                return unsafe { fp32_fma_avx512(decay, bias, iters) };
            }
        }
        SimdDispatch::Avx2Fma => {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                // SAFETY: AVX2 + FMA features verified dynamically.
                return unsafe { fp32_fma_avx2_fma(decay, bias, iters) };
            }
        }
        SimdDispatch::Scalar => {}
    }

    fp32_fma_scalar(decay, bias, iters)
}

/// Scalar reference FP32 FMA kernel (numerically equivalent to AVX2/AVX-512 within float epsilon).
#[must_use]
pub fn fp32_fma_scalar(decay: &[f32; 8], bias: &[f32; 8], iters: u64) -> f32 {
    let mut acc = [1.0_f32; FP32_TILE_LEN];
    for (i, a) in acc.iter_mut().enumerate() {
        *a = 1.0 + (i as f32) * 0.001;
    }

    for _ in 0..iters {
        for _ in 0..FP32_STEPS_PER_OUTER_ITER {
            for i in 0..FP32_TILE_LEN {
                acc[i] = acc[i] * decay[i % 8] + bias[i % 8];
            }
        }
    }

    acc.iter().sum()
}

/// AVX2 + FMA FP32 compute kernel holding 8 independent YMM accumulators + 2 operand YMMs
/// (`10 <= 16` live YMM registers -> zero register spills, saturating both FMA pipes!).
///
/// # Safety
/// Caller must ensure the current CPU supports the `avx2` and `fma` target features
/// (e.g., via `std::arch::is_x86_feature_detected!("avx2")` and `"fma"`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn fp32_fma_avx2_fma(decay: &[f32; 8], bias: &[f32; 8], iters: u64) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut init = [0.0_f32; FP32_TILE_LEN];
    for (i, v) in init.iter_mut().enumerate() {
        *v = 1.0 + (i as f32) * 0.001;
    }

    let d = unsafe { _mm256_loadu_ps(decay.as_ptr()) };
    let b = unsafe { _mm256_loadu_ps(bias.as_ptr()) };

    let mut sum_total = 0.0_f32;
    for half in 0..2 {
        let base = half * 64;
        let mut a0 = unsafe { _mm256_loadu_ps(init.as_ptr().add(base)) };
        let mut a1 = unsafe { _mm256_loadu_ps(init.as_ptr().add(base + 8)) };
        let mut a2 = unsafe { _mm256_loadu_ps(init.as_ptr().add(base + 16)) };
        let mut a3 = unsafe { _mm256_loadu_ps(init.as_ptr().add(base + 24)) };
        let mut a4 = unsafe { _mm256_loadu_ps(init.as_ptr().add(base + 32)) };
        let mut a5 = unsafe { _mm256_loadu_ps(init.as_ptr().add(base + 40)) };
        let mut a6 = unsafe { _mm256_loadu_ps(init.as_ptr().add(base + 48)) };
        let mut a7 = unsafe { _mm256_loadu_ps(init.as_ptr().add(base + 56)) };

        for _ in 0..iters {
            for _ in 0..FP32_STEPS_PER_OUTER_ITER {
                a0 = _mm256_fmadd_ps(a0, d, b);
                a1 = _mm256_fmadd_ps(a1, d, b);
                a2 = _mm256_fmadd_ps(a2, d, b);
                a3 = _mm256_fmadd_ps(a3, d, b);
                a4 = _mm256_fmadd_ps(a4, d, b);
                a5 = _mm256_fmadd_ps(a5, d, b);
                a6 = _mm256_fmadd_ps(a6, d, b);
                a7 = _mm256_fmadd_ps(a7, d, b);
            }
        }

        let s01 = _mm256_add_ps(a0, a1);
        let s23 = _mm256_add_ps(a2, a3);
        let s45 = _mm256_add_ps(a4, a5);
        let s67 = _mm256_add_ps(a6, a7);
        let s = _mm256_add_ps(_mm256_add_ps(s01, s23), _mm256_add_ps(s45, s67));
        let mut lanes = [0.0_f32; 8];
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), s) };
        sum_total += lanes.iter().sum::<f32>();
    }

    sum_total
}

/// AVX-512F FP32 compute kernel holding all 128 floats in 8 independent ZMM accumulators
/// (`10 <= 32` live ZMM registers -> zero register spills).
///
/// # Safety
/// Caller must ensure the current CPU supports the `avx512f` target feature
/// (e.g., via `std::arch::is_x86_feature_detected!("avx512f")`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
pub unsafe fn fp32_fma_avx512(decay: &[f32; 8], bias: &[f32; 8], iters: u64) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut init = [0.0_f32; FP32_TILE_LEN];
    for (i, v) in init.iter_mut().enumerate() {
        *v = 1.0 + (i as f32) * 0.001;
    }

    let mut d16 = [0.0_f32; 16];
    let mut b16 = [0.0_f32; 16];
    d16[..8].copy_from_slice(decay);
    d16[8..].copy_from_slice(decay);
    b16[..8].copy_from_slice(bias);
    b16[8..].copy_from_slice(bias);

    let d = unsafe { _mm512_loadu_ps(d16.as_ptr()) };
    let b = unsafe { _mm512_loadu_ps(b16.as_ptr()) };

    let mut a0 = unsafe { _mm512_loadu_ps(init.as_ptr()) };
    let mut a1 = unsafe { _mm512_loadu_ps(init.as_ptr().add(16)) };
    let mut a2 = unsafe { _mm512_loadu_ps(init.as_ptr().add(32)) };
    let mut a3 = unsafe { _mm512_loadu_ps(init.as_ptr().add(48)) };
    let mut a4 = unsafe { _mm512_loadu_ps(init.as_ptr().add(64)) };
    let mut a5 = unsafe { _mm512_loadu_ps(init.as_ptr().add(80)) };
    let mut a6 = unsafe { _mm512_loadu_ps(init.as_ptr().add(96)) };
    let mut a7 = unsafe { _mm512_loadu_ps(init.as_ptr().add(112)) };

    for _ in 0..iters {
        for _ in 0..FP32_STEPS_PER_OUTER_ITER {
            a0 = _mm512_fmadd_ps(a0, d, b);
            a1 = _mm512_fmadd_ps(a1, d, b);
            a2 = _mm512_fmadd_ps(a2, d, b);
            a3 = _mm512_fmadd_ps(a3, d, b);
            a4 = _mm512_fmadd_ps(a4, d, b);
            a5 = _mm512_fmadd_ps(a5, d, b);
            a6 = _mm512_fmadd_ps(a6, d, b);
            a7 = _mm512_fmadd_ps(a7, d, b);
        }
    }

    let s = _mm512_add_ps(
        _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)),
        _mm512_add_ps(_mm512_add_ps(a4, a5), _mm512_add_ps(a6, a7)),
    );
    let mut lanes = [0.0_f32; 16];
    unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), s) };
    lanes.iter().sum()
}

// ============================================================================
// Q4/INT8 Dot-Product Kernels (AVX-512 VNNI -> AVX2 -> Scalar; BIT-IDENTICAL!)
// ============================================================================

/// Executes `iters` repetitions of the 4-row x 1024-element Q4/INT8 dot-product tile
/// (`iters * INT8_OPS_PER_ITER` OPs), returning the exact integer dot-product sum.
#[must_use]
pub fn int8_q4_dot_dispatch(
    dispatch: SimdDispatch,
    weights: &[[u8; INT8_TILE_LEN]; INT8_TILE_ROWS],
    acts: &[i8; INT8_TILE_LEN],
    iters: u64,
) -> i64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    match dispatch {
        SimdDispatch::Avx512Vnni => {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vnni")
            {
                // SAFETY: AVX-512F + AVX-512 VNNI verified dynamically.
                return unsafe { int8_q4_dot_avx512_vnni(weights, acts, iters) };
            }
        }
        SimdDispatch::Avx512F | SimdDispatch::Avx2Fma => {
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 verified dynamically.
                return unsafe { int8_q4_dot_avx2(weights, acts, iters) };
            }
        }
        SimdDispatch::Scalar => {}
    }

    int8_q4_dot_scalar(weights, acts, iters)
}

/// Scalar exact integer reference for the Q4/INT8 dot-product tile.
#[must_use]
pub fn int8_q4_dot_scalar(
    weights: &[[u8; INT8_TILE_LEN]; INT8_TILE_ROWS],
    acts: &[i8; INT8_TILE_LEN],
    iters: u64,
) -> i64 {
    let mut total = 0_i64;
    for _ in 0..iters {
        let mut tile_sum = 0_i32;
        for row in weights {
            for j in 0..INT8_TILE_LEN {
                tile_sum += (row[j] as i32) * (acts[j] as i32);
            }
        }
        total += tile_sum as i64;
    }
    total
}

/// AVX2 register-tiled Q4/INT8 dot-product kernel (`vpmaddubsw` 4-way i16 accumulation ->
/// `vpmaddwd` -> `vpaddd`), matching `llama.cpp`'s `Q4_K x Q8_K` inner GEMM instruction mix.
///
/// With `weights` in `0..=15` and `acts` in `-64..=62`, the 4-way `i16` partial sum is strictly
/// bounded within `[-7680, +7680] << 32767` (zero saturation -> bit-identical to scalar!).
///
/// # Safety
/// Caller must ensure the current CPU supports the `avx2` target feature
/// (e.g., via `std::arch::is_x86_feature_detected!("avx2")`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
pub unsafe fn int8_q4_dot_avx2(
    weights: &[[u8; INT8_TILE_LEN]; INT8_TILE_ROWS],
    acts: &[i8; INT8_TILE_LEN],
    iters: u64,
) -> i64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let ones = _mm256_set1_epi16(1);
    let w0 = weights[0].as_ptr();
    let w1 = weights[1].as_ptr();
    let w2 = weights[2].as_ptr();
    let w3 = weights[3].as_ptr();
    let ap = acts.as_ptr();

    let mut total = 0_i64;
    let mut remaining = iters;

    // Drain 32-bit accumulators into `i64` every <= 256 tile iterations so `i32` never overflows.
    while remaining > 0 {
        let chunk = remaining.min(256);
        remaining -= chunk;

        let mut acc0 = _mm256_setzero_si256();
        let mut acc1 = _mm256_setzero_si256();
        let mut acc2 = _mm256_setzero_si256();
        let mut acc3 = _mm256_setzero_si256();

        for _ in 0..chunk {
            let mut off = 0usize;
            while off < INT8_TILE_LEN {
                unsafe {
                    let a0 = _mm256_loadu_si256(ap.add(off).cast::<__m256i>());
                    let a1 = _mm256_loadu_si256(ap.add(off + 32).cast::<__m256i>());
                    let a2 = _mm256_loadu_si256(ap.add(off + 64).cast::<__m256i>());
                    let a3 = _mm256_loadu_si256(ap.add(off + 96).cast::<__m256i>());

                    // Row 0
                    let r0 = _mm256_add_epi16(
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w0.add(off).cast()), a0),
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w0.add(off + 32).cast()), a1),
                        ),
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w0.add(off + 64).cast()), a2),
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w0.add(off + 96).cast()), a3),
                        ),
                    );
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(r0, ones));

                    // Row 1
                    let r1 = _mm256_add_epi16(
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w1.add(off).cast()), a0),
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w1.add(off + 32).cast()), a1),
                        ),
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w1.add(off + 64).cast()), a2),
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w1.add(off + 96).cast()), a3),
                        ),
                    );
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(r1, ones));

                    // Row 2
                    let r2 = _mm256_add_epi16(
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w2.add(off).cast()), a0),
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w2.add(off + 32).cast()), a1),
                        ),
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w2.add(off + 64).cast()), a2),
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w2.add(off + 96).cast()), a3),
                        ),
                    );
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(r2, ones));

                    // Row 3
                    let r3 = _mm256_add_epi16(
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w3.add(off).cast()), a0),
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w3.add(off + 32).cast()), a1),
                        ),
                        _mm256_add_epi16(
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w3.add(off + 64).cast()), a2),
                            _mm256_maddubs_epi16(_mm256_loadu_si256(w3.add(off + 96).cast()), a3),
                        ),
                    );
                    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(r3, ones));
                }
                off += 128;
            }
        }

        let sum_vec = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
        let mut lanes = [0_i32; 8];
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), sum_vec) };
        total += lanes.iter().map(|&v| v as i64).sum::<i64>();
    }

    total
}

/// AVX-512 VNNI Q4/INT8 dot-product kernel (`vpdpbusd`, 64 MACs = 128 OPs per instruction).
///
/// # Safety
/// Caller must ensure the current CPU supports the `avx512f` and `avx512vnni` target features
/// (e.g., via `std::arch::is_x86_feature_detected!("avx512f")` and `"avx512vnni"`).
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f", enable = "avx512vnni")]
pub unsafe fn int8_q4_dot_avx512_vnni(
    weights: &[[u8; INT8_TILE_LEN]; INT8_TILE_ROWS],
    acts: &[i8; INT8_TILE_LEN],
    iters: u64,
) -> i64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let w0 = weights[0].as_ptr();
    let w1 = weights[1].as_ptr();
    let w2 = weights[2].as_ptr();
    let w3 = weights[3].as_ptr();
    let ap = acts.as_ptr();

    let mut total = 0_i64;
    let mut remaining = iters;

    while remaining > 0 {
        let chunk = remaining.min(256);
        remaining -= chunk;

        let mut acc0 = _mm512_setzero_si512();
        let mut acc1 = _mm512_setzero_si512();
        let mut acc2 = _mm512_setzero_si512();
        let mut acc3 = _mm512_setzero_si512();

        for _ in 0..chunk {
            let mut off = 0usize;
            while off < INT8_TILE_LEN {
                unsafe {
                    let a0 = _mm512_loadu_si512(ap.add(off).cast());
                    let a1 = _mm512_loadu_si512(ap.add(off + 64).cast());

                    acc0 = _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(w0.add(off).cast()), a0);
                    acc0 =
                        _mm512_dpbusd_epi32(acc0, _mm512_loadu_si512(w0.add(off + 64).cast()), a1);

                    acc1 = _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512(w1.add(off).cast()), a0);
                    acc1 =
                        _mm512_dpbusd_epi32(acc1, _mm512_loadu_si512(w1.add(off + 64).cast()), a1);

                    acc2 = _mm512_dpbusd_epi32(acc2, _mm512_loadu_si512(w2.add(off).cast()), a0);
                    acc2 =
                        _mm512_dpbusd_epi32(acc2, _mm512_loadu_si512(w2.add(off + 64).cast()), a1);

                    acc3 = _mm512_dpbusd_epi32(acc3, _mm512_loadu_si512(w3.add(off).cast()), a0);
                    acc3 =
                        _mm512_dpbusd_epi32(acc3, _mm512_loadu_si512(w3.add(off + 64).cast()), a1);
                }
                off += 128;
            }
        }

        let sum_vec = _mm512_add_epi32(_mm512_add_epi32(acc0, acc1), _mm512_add_epi32(acc2, acc3));
        let mut lanes = [0_i32; 16];
        unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast(), sum_vec) };
        total += lanes.iter().map(|&v| v as i64).sum::<i64>();
    }

    total
}
