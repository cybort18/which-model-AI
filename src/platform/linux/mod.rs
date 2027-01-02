//! Linux (`x86_64`) hardware discovery and backend implementation.
//!
//! - CPU & RAM: `/proc/meminfo`, cgroup v2/v1 memory and CPU quotas, sysfs CPU topology
//!   and L3 cache probing (with safe `0` fallback), shared `x86_cpuid` brand/SIMD detection,
//!   and `sched_setaffinity` worker pinning.
//! - GPU (when compiled with `gpu` feature on Linux): Vulkan adapter enumeration, `ash`
//!   device-local memory / `VK_EXT_memory_budget` / sysfs cross-check, and `wgpu` compute
//!   micro-benchmarks.

pub mod cpu_ram;
#[cfg(all(target_os = "linux", feature = "gpu"))]
pub mod vulkan;

#[cfg(test)]
mod tests;

use crate::bench::benchmark_cpu_with_pinner;
use crate::platform::{
    CpuBackend, CpuBenchConfig, CpuBenchmarkResult, CpuInfo, GpuAdapterInfo, GpuBackend,
    GpuBenchConfig, GpuBenchmarkResult, HardwareProbe, MemoryInfo, PlatformError,
};

/// Native Linux hardware probe, CPU micro-benchmark backend, and Vulkan `wgpu` GPU backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxPlatform;

impl LinuxPlatform {
    /// Creates a new [`LinuxPlatform`] instance.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl HardwareProbe for LinuxPlatform {
    fn probe_cpu(&self) -> Result<CpuInfo, PlatformError> {
        cpu_ram::probe_cpu_info()
    }

    fn probe_memory(&self) -> Result<MemoryInfo, PlatformError> {
        cpu_ram::probe_memory_info()
    }

    fn probe_gpus(&self) -> Result<Vec<GpuAdapterInfo>, PlatformError> {
        #[cfg(all(target_os = "linux", feature = "gpu"))]
        {
            vulkan::probe_gpu_adapters()
        }
        #[cfg(not(all(target_os = "linux", feature = "gpu")))]
        {
            Ok(Vec::new())
        }
    }
}

impl CpuBackend for LinuxPlatform {
    fn benchmark_cpu(
        &self,
        cpu: &CpuInfo,
        memory: &MemoryInfo,
        config: &CpuBenchConfig,
    ) -> Result<CpuBenchmarkResult, PlatformError> {
        let affinities = cpu_ram::probe_p_core_affinities().unwrap_or_default();
        benchmark_cpu_with_pinner(cpu, memory, config, |worker_idx| {
            if let Some(&cpu_id) = affinities.get(worker_idx) {
                cpu_ram::pin_current_thread(cpu_id);
            }
        })
    }
}

impl GpuBackend for LinuxPlatform {
    fn benchmark_gpu(
        &self,
        adapter: &GpuAdapterInfo,
        config: &GpuBenchConfig,
    ) -> Result<GpuBenchmarkResult, PlatformError> {
        #[cfg(all(target_os = "linux", feature = "gpu"))]
        {
            let host_avail = cpu_ram::probe_memory_info()
                .ok()
                .map(|m| m.avail_phys_bytes);
            crate::bench::gpu_wgpu::benchmark_gpu_wgpu(adapter, config, host_avail)
        }
        #[cfg(not(all(target_os = "linux", feature = "gpu")))]
        {
            let _ = (adapter, config);
            Err(PlatformError::UnsupportedHardware(
                "GPU benchmarking is disabled in CPU-only build (compiled without `gpu` feature)"
                    .to_owned(),
            ))
        }
    }
}
