//! OS-agnostic CPU and GPU hardware micro-benchmark engine.
//!
//! - [`cpu_stream`]: McCalpin (1995) cache-bypassing STREAM Triad (`24 B/elem` `f64`) plus
//!   read-only streaming diagnostic pass over physical P-cores.
//! - [`cpu_compute`]: Runtime-dispatched SIMD (`AVX-512` -> `AVX2+FMA` -> scalar) FP32 FMA and
//!   Q4/INT8 dot-product micro-kernels with warmup, burst, and sustained thermal `tau` sampling.
//! - `gpu_wgpu` (when compiled with `gpu` feature): DX12 (Windows, explicit FXC `d3dcompiler_47.dll`)
//!   and Vulkan (Linux) `wgpu 31.0.1` VRAM/UMA STREAM Triad bandwidth, TDR-safe register-tiled FP32
//!   FMA compute, and Discrete PCIe H2D/D2H.

pub mod cpu_compute;
pub mod cpu_stream;
#[cfg(feature = "gpu")]
pub mod gpu_wgpu;

#[cfg(test)]
mod tests;

use crate::platform::{
    CpuBackend, CpuBenchConfig, CpuBenchmarkResult, CpuInfo, MemoryInfo, PlatformError,
};

pub(crate) fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

/// Generic portable [`CpuBackend`] implementation (runs without OS-specific core pinning).
///
/// OS backends such as `platform::windows::WindowsPlatform` invoke [`benchmark_cpu_with_pinner`]
/// directly so worker threads are pinned one-per-physical-P-core.
#[derive(Debug, Default, Clone, Copy)]
pub struct PortableCpuBackend;

impl CpuBackend for PortableCpuBackend {
    fn benchmark_cpu(
        &self,
        cpu: &CpuInfo,
        memory: &MemoryInfo,
        config: &CpuBenchConfig,
    ) -> Result<CpuBenchmarkResult, PlatformError> {
        benchmark_cpu_with_pinner(cpu, memory, config, |_| {})
    }
}

/// Runs the full CPU micro-benchmark suite (STREAM Triad + Read-only streaming, Q4/INT8
/// dot-product, and FP32 FMA burst/sustained thermal `tau` window) across physical P-cores,
/// invoking `pin_worker(worker_idx)` once inside each spawned worker thread.
pub fn benchmark_cpu_with_pinner<F>(
    cpu: &CpuInfo,
    memory: &MemoryInfo,
    config: &CpuBenchConfig,
    pin_worker: F,
) -> Result<CpuBenchmarkResult, PlatformError>
where
    F: Fn(usize) + Sync,
{
    let threads = cpu.preferred_bench_threads().max(1);

    // 1. Memory bandwidth first (low thermal load, avoids hot-SoC bias on DRAM controller).
    let stream_res = cpu_stream::run_stream_benchmark(
        cpu.l3_cache_bytes,
        memory.avail_phys_bytes,
        config.min_array_bytes,
        threads,
        config.stream_iterations.max(3),
        &pin_worker,
    )?;

    // 2. SIMD compute (warmup -> burst INT8 Q4-dot -> burst+sustained FP32 FMA -> tau).
    let compute_res = cpu_compute::run_compute_benchmark(threads, config, &pin_worker)?;

    Ok(CpuBenchmarkResult {
        ram_bandwidth_gb_s: stream_res.triad_gb_s,
        ram_read_bandwidth_gb_s: Some(stream_res.read_only_gb_s),
        fp32_gflops: compute_res.fp32_burst_gflops,
        int8_gops: Some(compute_res.int8_burst_gops),
        thermal_stability_ratio: Some(compute_res.thermal_tau),
        threads_used: threads,
        working_set_bytes: stream_res.working_set_bytes,
        bypasses_l3_per_array: Some(stream_res.bypasses_l3_per_array),
    })
}
