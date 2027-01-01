//! McCalpin (1995) STREAM sustainable memory bandwidth micro-benchmark (`stream.c` v5.10).
//!
//! - Exact STREAM Triad (`a[i] = b[i] + q * c[i]`): `3 * sizeof(f64) = 24` bytes/element.
//! - Cache-bypass working set sizing (`>= max(4 * L3, 32 MiB)` per array), strictly capped at
//!   `<= min(25% of avail_phys, 2048 MiB)` total working set (`>= 16 MiB` floor) so large-L3
//!   X3D CPUs bypass L3 when RAM permits without triggering Windows pagefile thrashing.
//! - Multi-threaded over physical P-cores via `std::thread::scope` + `std::sync::Barrier` with
//!   parallel first-touch initialization and `std::hint::black_box` elision guards.
//! - Also reports a diagnostic read-only streaming bandwidth metric alongside Triad.

use crate::platform::{DECIMAL_GIGA, PlatformError};
use std::hint::black_box;
use std::mem::size_of;
use std::sync::Barrier;
use std::time::Instant;

/// Minimum safe total working-set floor across the 3 Triad arrays (`16 MiB`).
pub const STREAM_MIN_WORKING_SET_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum safe total working-set cap across the 3 Triad arrays (`2048 MiB`).
/// Sized so 96–128 MiB 3D V-Cache CPUs satisfy `4 * L3` per array (`1,152–1,536 MiB` total)
/// when host free RAM permits (`<= 25% of avail_phys`), while small-L3 hosts stay unchanged.
pub const STREAM_MAX_WORKING_SET_BYTES: u64 = 2048 * 1024 * 1024;
/// Default minimum single-array size (`32 MiB`) when L3 is small (`<= 8 MiB`).
pub const STREAM_DEFAULT_MIN_ARRAY_BYTES: u64 = 32 * 1024 * 1024;
/// Exact STREAM Triad scalar constant matching McCalpin `stream.c`.
const TRIAD_SCALAR: f64 = 3.0;

/// Computed STREAM buffer geometry guaranteed aligned to cache lines and SIMD vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSizingPlan {
    /// Elements (`f64`) per array (`a`, `b`, `c`).
    pub elements_per_array: usize,
    /// Exact byte size of a single array (`elements_per_array * 8`).
    pub bytes_per_array: u64,
    /// Total 3-array Triad working set in bytes (`3 * bytes_per_array`).
    pub total_working_set_bytes: u64,
    /// True if each single array satisfies McCalpin's `>= 4 * L3` cache-bypass criterion.
    pub bypasses_l3_per_array: bool,
}

/// Computes safe, cache-bypassing STREAM Triad buffer sizes:
/// - Targets `array_bytes >= max(4 * l3_cache_bytes, min_array_bytes)` (3 arrays total).
/// - Strictly caps total working set at `<= min(25% of avail_phys_bytes, 2048 MiB)`.
/// - Enforces a `>= 16 MiB` total working-set floor so degenerate inputs never allocate 0 bytes.
/// - Aligns each thread's chunk to a 4 KiB OS page boundary (`512 * threads` `f64` elements)
///   when it fits inside `max_total` (falling back to 64 B alignment on extreme thread counts).
#[must_use]
pub fn compute_stream_sizing(
    l3_cache_bytes: u64,
    avail_phys_bytes: u64,
    min_array_bytes: u64,
    threads: u32,
) -> StreamSizingPlan {
    let thread_count = (threads.max(1)) as u64;
    let effective_min_array = if min_array_bytes > 0 {
        min_array_bytes
    } else {
        STREAM_DEFAULT_MIN_ARRAY_BYTES
    };
    let desired_per_array = l3_cache_bytes.saturating_mul(4).max(effective_min_array);
    let desired_total = desired_per_array.saturating_mul(3);

    let ram_quarter = avail_phys_bytes / 4;
    let max_total = ram_quarter.clamp(STREAM_MIN_WORKING_SET_BYTES, STREAM_MAX_WORKING_SET_BYTES);

    // Align per-array element count to 4 KiB OS page boundaries per thread (`512 * threads` f64s)
    // to minimize cross-node boundary page sharing on NUMA hosts, falling back to 64 B alignment
    // (`8 * threads` f64s, or `8` on extreme synthetic thread counts) so downward rounding never
    // violates the `16 MiB` floor or pushes `total_working_set_bytes` above `max_total`.
    let page_align = 512u64.saturating_mul(thread_count).max(512);
    let cache_line_align = 8u64.saturating_mul(thread_count).max(8);
    let max_elems_per_array = (max_total / 3) / (size_of::<f64>() as u64);
    let min_elems_per_array = STREAM_MIN_WORKING_SET_BYTES.div_ceil(3) / (size_of::<f64>() as u64);
    let page_aligned_max = (max_elems_per_array / page_align) * page_align;
    let elem_align = if page_align <= max_elems_per_array && page_aligned_max >= min_elems_per_array
    {
        page_align
    } else if cache_line_align <= max_elems_per_array {
        cache_line_align
    } else {
        8.min(max_elems_per_array.max(1))
    };
    let max_aligned_elems = ((max_elems_per_array / elem_align) * elem_align)
        .max(elem_align)
        .min(max_elems_per_array.max(1));

    let aligned_elems = if desired_total <= max_total {
        let min_per_array = STREAM_MIN_WORKING_SET_BYTES.div_ceil(3);
        let target_per_array = desired_per_array.max(min_per_array);
        let desired_elems = target_per_array.div_ceil(size_of::<f64>() as u64);
        let rounded_up = desired_elems
            .div_ceil(elem_align)
            .saturating_mul(elem_align)
            .max(elem_align);
        rounded_up.min(max_aligned_elems)
    } else {
        max_aligned_elems
    };

    let elements_per_array = usize::try_from(aligned_elems).unwrap_or(usize::MAX / 24);
    let bytes_per_array = (elements_per_array as u64) * (size_of::<f64>() as u64);
    let total_working_set_bytes = bytes_per_array.saturating_mul(3);
    let bypasses_l3_per_array =
        l3_cache_bytes == 0 || bytes_per_array >= l3_cache_bytes.saturating_mul(4);

    StreamSizingPlan {
        elements_per_array,
        bytes_per_array,
        total_working_set_bytes,
        bypasses_l3_per_array,
    }
}

/// Result of the CPU STREAM Triad and read-only memory streaming micro-benchmark.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamBenchResult {
    /// Sustainable STREAM Triad bandwidth in **decimal GB/s** (`3 * N * 8 / (t_min * 10^9)`).
    pub triad_gb_s: f64,
    /// Diagnostic read-only streaming bandwidth in **decimal GB/s** (`3 * N * 8 / (t_min * 10^9)`).
    pub read_only_gb_s: f64,
    /// Total allocated working set across `a`, `b`, `c` in **bytes**.
    pub working_set_bytes: u64,
    /// Minimum observed single-pass Triad duration in milliseconds.
    pub min_triad_pass_ms: f64,
    /// Whether each single array satisfied McCalpin's `>= 4 * L3` cache-bypass target.
    pub bypasses_l3_per_array: bool,
}

/// Runs multi-threaded STREAM Triad (`a[i] = b[i] + q * c[i]`) and read-only streaming across
/// `threads` workers using [`compute_stream_sizing`].
pub fn run_stream_benchmark<F>(
    l3_cache_bytes: u64,
    avail_phys_bytes: u64,
    min_array_bytes: u64,
    threads: u32,
    timed_iterations: u32,
    pin_worker: &F,
) -> Result<StreamBenchResult, PlatformError>
where
    F: Fn(usize) + Sync,
{
    let plan = compute_stream_sizing(l3_cache_bytes, avail_phys_bytes, min_array_bytes, threads);
    let mut result = run_stream_with_elements(
        plan.elements_per_array,
        threads,
        timed_iterations,
        pin_worker,
    )?;
    result.bypasses_l3_per_array = plan.bypasses_l3_per_array;
    Ok(result)
}

/// Executes STREAM Triad and read-only streaming on 3 arrays of exact length `elements_per_array`.
pub fn run_stream_with_elements<F>(
    elements_per_array: usize,
    threads: u32,
    timed_iterations: u32,
    pin_worker: &F,
) -> Result<StreamBenchResult, PlatformError>
where
    F: Fn(usize) + Sync,
{
    let thread_count = (threads.max(1) as usize).min(elements_per_array.max(1));
    let elem_align = 8 * thread_count;
    let n = (elements_per_array / elem_align) * elem_align;
    if n == 0 {
        return Err(PlatformError::BenchmarkFailed(
            "STREAM array length rounded to zero".to_owned(),
        ));
    }

    let iters = timed_iterations.max(1) as usize;
    let chunk_len = n / thread_count;

    // Demand-zero virtual allocations; physical pages are faulted in parallel by each worker
    // during the first-touch initialization phase below.
    let mut a = vec![0.0_f64; n];
    let mut b = vec![0.0_f64; n];
    let mut c = vec![0.0_f64; n];

    let triad_barrier = Barrier::new(thread_count);
    let mut min_triad_secs = f64::INFINITY;
    let mut min_read_secs = f64::INFINITY;

    let (all_triad_spans, all_read_spans) = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(thread_count);
        let a_chunks = a.chunks_exact_mut(chunk_len);
        let b_chunks = b.chunks_exact_mut(chunk_len);
        let c_chunks = c.chunks_exact_mut(chunk_len);

        for (tid, ((a_c, b_c), c_c)) in a_chunks.zip(b_chunks).zip(c_chunks).enumerate() {
            let barrier = &triad_barrier;
            handles.push(scope.spawn(move || {
                pin_worker(tid);

                // Parallel first-touch page initialization on each worker's pinned core.
                for i in 0..a_c.len() {
                    a_c[i] = 1.0;
                    b_c[i] = 2.0;
                    c_c[i] = 0.5;
                }
                black_box(a_c[0]);
                barrier.wait();

                let mut local_triad_spans = Vec::with_capacity(iters);
                // Iteration 0 = warmup (discarded per McCalpin stream.c v5.10).
                // Record `(t_start, t_end)` on EVERY worker so the pass duration is true
                // wall-clock `max_end - min_start`, immune to Windows barrier wake-skew.
                for pass in 0..=iters {
                    barrier.wait();
                    let t_start = Instant::now();
                    stream_triad_slice(a_c, b_c, c_c, TRIAD_SCALAR);
                    black_box(a_c[a_c.len() - 1]);
                    let t_end = Instant::now();
                    barrier.wait();
                    if pass > 0 {
                        local_triad_spans.push((t_start, t_end));
                    }
                }

                // Read-only streaming diagnostic pass (mirrors LLM autoregressive weight reads).
                let read_iters = iters.clamp(1, 5);
                let mut local_read_spans = Vec::with_capacity(read_iters);
                for pass in 0..=read_iters {
                    barrier.wait();
                    let t_start = Instant::now();
                    let acc = stream_read_only_slice(a_c, b_c, c_c);
                    black_box(acc);
                    let t_end = Instant::now();
                    barrier.wait();
                    if pass > 0 {
                        local_read_spans.push((t_start, t_end));
                    }
                }

                (local_triad_spans, local_read_spans)
            }));
        }

        let mut triad_threads = Vec::with_capacity(thread_count);
        let mut read_threads = Vec::with_capacity(thread_count);
        for h in handles {
            if let Ok((triad_vec, read_vec)) = h.join() {
                triad_threads.push(triad_vec);
                read_threads.push(read_vec);
            }
        }
        (triad_threads, read_threads)
    });

    if all_triad_spans.len() != thread_count || all_read_spans.len() != thread_count {
        return Err(PlatformError::BenchmarkFailed(
            "STREAM worker thread failed to complete".to_owned(),
        ));
    }

    for dt in aggregate_pass_wall_secs(&all_triad_spans) {
        if dt > 0.0 && dt < min_triad_secs {
            min_triad_secs = dt;
        }
    }
    for dt in aggregate_pass_wall_secs(&all_read_spans) {
        if dt > 0.0 && dt < min_read_secs {
            min_read_secs = dt;
        }
    }

    if !min_triad_secs.is_finite() || min_triad_secs <= 0.0 {
        return Err(PlatformError::BenchmarkFailed(
            "STREAM Triad failed to measure positive pass duration".to_owned(),
        ));
    }

    let working_set_bytes = (3 * n * size_of::<f64>()) as u64;
    let bytes_moved = working_set_bytes as f64;
    let triad_gb_s = bytes_moved / (min_triad_secs * DECIMAL_GIGA);
    let read_only_gb_s = if min_read_secs.is_finite() && min_read_secs > 0.0 {
        bytes_moved / (min_read_secs * DECIMAL_GIGA)
    } else {
        triad_gb_s
    };

    Ok(StreamBenchResult {
        triad_gb_s,
        read_only_gb_s,
        working_set_bytes,
        min_triad_pass_ms: min_triad_secs * 1_000.0,
        bypasses_l3_per_array: false,
    })
}

/// Aggregates per-thread `(t_start, t_end)` timestamps across all workers for each
/// barrier-synchronized pass into exact wall-clock pass durations `max_end - min_start`.
pub(crate) fn aggregate_pass_wall_secs(all_thread_spans: &[Vec<(Instant, Instant)>]) -> Vec<f64> {
    if all_thread_spans.is_empty() {
        return Vec::new();
    }
    let pass_count = all_thread_spans.iter().map(Vec::len).min().unwrap_or(0);
    let mut durations = Vec::with_capacity(pass_count);
    for p in 0..pass_count {
        let mut min_start = all_thread_spans[0][p].0;
        let mut max_end = all_thread_spans[0][p].1;
        for spans in &all_thread_spans[1..] {
            let (s, e) = spans[p];
            if s < min_start {
                min_start = s;
            }
            if e > max_end {
                max_end = e;
            }
        }
        durations.push(max_end.saturating_duration_since(min_start).as_secs_f64());
    }
    durations
}

/// Dispatches `a[i] = b[i] + scalar * c[i]` to the widest available SIMD ISA.
pub(crate) fn stream_triad_slice(a: &mut [f64], b: &[f64], c: &[f64], scalar: f64) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), c.len());

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support verified dynamically immediately above.
            unsafe { stream_triad_avx512(a, b, c, scalar) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: AVX2 + FMA support verified dynamically immediately above.
            unsafe { stream_triad_avx2_fma(a, b, c, scalar) };
            return;
        }
    }

    stream_triad_scalar(a, b, c, scalar);
}

pub(crate) fn stream_triad_scalar(a: &mut [f64], b: &[f64], c: &[f64], scalar: f64) {
    for ((av, &bv), &cv) in a.iter_mut().zip(b.iter()).zip(c.iter()) {
        *av = bv + scalar * cv;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn stream_triad_avx2_fma(a: &mut [f64], b: &[f64], c: &[f64], scalar: f64) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = a.len().min(b.len()).min(c.len());
    let q = _mm256_set1_pd(scalar);
    let a_ptr = a.as_mut_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_ptr();

    // Scalar prologue until `a` is 32-byte aligned (required by `vmovntpd` streaming stores).
    let mut i = 0usize;
    while i < len && !(a_ptr.wrapping_add(i) as usize).is_multiple_of(32) {
        a[i] = b[i] + scalar * c[i];
        i += 1;
    }
    // Unroll 4x (16 f64 = 128 B = 2 cache lines per iteration) to saturate DRAM fill buffers.
    // Non-temporal stores bypass write-allocate RFO traffic, matching the STREAM minimum
    // 24 B/elem accounting that `eta_bw` was calibrated against.
    while i + 16 <= len {
        unsafe {
            let b0 = _mm256_loadu_pd(b_ptr.add(i));
            let c0 = _mm256_loadu_pd(c_ptr.add(i));
            let b1 = _mm256_loadu_pd(b_ptr.add(i + 4));
            let c1 = _mm256_loadu_pd(c_ptr.add(i + 4));
            let b2 = _mm256_loadu_pd(b_ptr.add(i + 8));
            let c2 = _mm256_loadu_pd(c_ptr.add(i + 8));
            let b3 = _mm256_loadu_pd(b_ptr.add(i + 12));
            let c3 = _mm256_loadu_pd(c_ptr.add(i + 12));

            _mm256_stream_pd(a_ptr.add(i), _mm256_fmadd_pd(q, c0, b0));
            _mm256_stream_pd(a_ptr.add(i + 4), _mm256_fmadd_pd(q, c1, b1));
            _mm256_stream_pd(a_ptr.add(i + 8), _mm256_fmadd_pd(q, c2, b2));
            _mm256_stream_pd(a_ptr.add(i + 12), _mm256_fmadd_pd(q, c3, b3));
        }
        i += 16;
    }
    _mm_sfence();
    while i < len {
        a[i] = b[i] + scalar * c[i];
        i += 1;
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn stream_triad_avx512(a: &mut [f64], b: &[f64], c: &[f64], scalar: f64) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = a.len().min(b.len()).min(c.len());
    let q = _mm512_set1_pd(scalar);
    let a_ptr = a.as_mut_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_ptr();

    // Scalar prologue until `a` is 64-byte aligned (required by 512-bit streaming stores).
    let mut i = 0usize;
    while i < len && !(a_ptr.wrapping_add(i) as usize).is_multiple_of(64) {
        a[i] = b[i] + scalar * c[i];
        i += 1;
    }
    while i + 16 <= len {
        unsafe {
            let b0 = _mm512_loadu_pd(b_ptr.add(i));
            let c0 = _mm512_loadu_pd(c_ptr.add(i));
            let b1 = _mm512_loadu_pd(b_ptr.add(i + 8));
            let c1 = _mm512_loadu_pd(c_ptr.add(i + 8));

            _mm512_stream_pd(a_ptr.add(i), _mm512_fmadd_pd(q, c0, b0));
            _mm512_stream_pd(a_ptr.add(i + 8), _mm512_fmadd_pd(q, c1, b1));
        }
        i += 16;
    }
    _mm_sfence();
    while i < len {
        a[i] = b[i] + scalar * c[i];
        i += 1;
    }
}

/// Dispatches pure read-only streaming summation over `a`, `b`, `c` (`3 * N * 8` read bytes).
pub(crate) fn stream_read_only_slice(a: &[f64], b: &[f64], c: &[f64]) -> f64 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F support verified dynamically immediately above.
            return unsafe { stream_read_only_avx512(a, b, c) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified dynamically immediately above.
            return unsafe { stream_read_only_avx2(a, b, c) };
        }
    }

    stream_read_only_scalar(a, b, c)
}

pub(crate) fn stream_read_only_scalar(a: &[f64], b: &[f64], c: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    for ((&av, &bv), &cv) in a.iter().zip(b.iter()).zip(c.iter()) {
        s0 += av;
        s1 += bv;
        s2 += cv;
    }
    s0 + s1 + s2
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn stream_read_only_avx2(a: &[f64], b: &[f64], c: &[f64]) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = a.len().min(b.len()).min(c.len());
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_ptr();

    let mut acc0 = _mm256_setzero_pd();
    let mut acc1 = _mm256_setzero_pd();
    let mut acc2 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            acc0 = _mm256_add_pd(acc0, _mm256_loadu_pd(a_ptr.add(i)));
            acc1 = _mm256_add_pd(acc1, _mm256_loadu_pd(b_ptr.add(i)));
            acc2 = _mm256_add_pd(acc2, _mm256_loadu_pd(c_ptr.add(i)));

            acc0 = _mm256_add_pd(acc0, _mm256_loadu_pd(a_ptr.add(i + 4)));
            acc1 = _mm256_add_pd(acc1, _mm256_loadu_pd(b_ptr.add(i + 4)));
            acc2 = _mm256_add_pd(acc2, _mm256_loadu_pd(c_ptr.add(i + 4)));
        }
        i += 8;
    }

    let combined = _mm256_add_pd(_mm256_add_pd(acc0, acc1), acc2);
    let mut lanes = [0.0_f64; 4];
    unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), combined) };
    let mut total = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    while i < len {
        total += a[i] + b[i] + c[i];
        i += 1;
    }
    total
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
unsafe fn stream_read_only_avx512(a: &[f64], b: &[f64], c: &[f64]) -> f64 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let len = a.len().min(b.len()).min(c.len());
    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_ptr();

    let mut acc0 = _mm512_setzero_pd();
    let mut acc1 = _mm512_setzero_pd();
    let mut acc2 = _mm512_setzero_pd();
    let mut i = 0usize;
    while i + 8 <= len {
        unsafe {
            acc0 = _mm512_add_pd(acc0, _mm512_loadu_pd(a_ptr.add(i)));
            acc1 = _mm512_add_pd(acc1, _mm512_loadu_pd(b_ptr.add(i)));
            acc2 = _mm512_add_pd(acc2, _mm512_loadu_pd(c_ptr.add(i)));
        }
        i += 8;
    }

    let combined = _mm512_add_pd(_mm512_add_pd(acc0, acc1), acc2);
    let mut lanes = [0.0_f64; 8];
    unsafe { _mm512_storeu_pd(lanes.as_mut_ptr(), combined) };
    let mut total: f64 = lanes.iter().sum();
    while i < len {
        total += a[i] + b[i] + c[i];
        i += 1;
    }
    total
}
