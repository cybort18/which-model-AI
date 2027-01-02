//! Windows (`x86_64-pc-windows-msvc`) hardware discovery and backend implementation.
//!
//! - Win32 CPU topology/L3/P-core probe (`GetLogicalProcessorInformationEx`), RAM probe
//!   (`GlobalMemoryStatusEx`), shared x86 CPUID brand/SIMD detection, and P-core thread affinity
//!   pinning (`SetThreadGroupAffinity`).
//! - DXGI 1.4/1.6 GPU enumeration + DX12 `wgpu` compute micro-benchmarks (behind `gpu` feature).

pub mod cpu_ram;
#[cfg(feature = "gpu")]
pub mod dxgi;

use crate::bench::benchmark_cpu_with_pinner;
#[cfg(feature = "gpu")]
use crate::bench::gpu_wgpu::benchmark_gpu_dx12;
use crate::platform::{
    CpuBackend, CpuBenchConfig, CpuBenchmarkResult, CpuInfo, GpuAdapterInfo, GpuBackend,
    GpuBenchConfig, GpuBenchmarkResult, HardwareProbe, MemoryInfo, PlatformError,
};

/// Native Windows hardware probe, CPU micro-benchmark backend, and DX12 `wgpu` GPU backend.
#[derive(Debug, Default, Clone, Copy)]
pub struct WindowsPlatform;

impl WindowsPlatform {
    /// Creates a new [`WindowsPlatform`] instance.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl HardwareProbe for WindowsPlatform {
    fn probe_cpu(&self) -> Result<CpuInfo, PlatformError> {
        cpu_ram::probe_cpu_info()
    }

    fn probe_memory(&self) -> Result<MemoryInfo, PlatformError> {
        cpu_ram::probe_memory_info()
    }

    fn probe_gpus(&self) -> Result<Vec<GpuAdapterInfo>, PlatformError> {
        #[cfg(feature = "gpu")]
        {
            dxgi::probe_gpu_adapters()
        }
        #[cfg(not(feature = "gpu"))]
        {
            Ok(Vec::new())
        }
    }
}

impl CpuBackend for WindowsPlatform {
    fn benchmark_cpu(
        &self,
        cpu: &CpuInfo,
        memory: &MemoryInfo,
        config: &CpuBenchConfig,
    ) -> Result<CpuBenchmarkResult, PlatformError> {
        let affinities = cpu_ram::probe_p_core_affinities().unwrap_or_default();
        benchmark_cpu_with_pinner(cpu, memory, config, |worker_idx| {
            if let Some(&aff) = affinities.get(worker_idx) {
                cpu_ram::pin_current_thread(aff);
            }
        })
    }
}

impl GpuBackend for WindowsPlatform {
    fn benchmark_gpu(
        &self,
        adapter: &GpuAdapterInfo,
        config: &GpuBenchConfig,
    ) -> Result<GpuBenchmarkResult, PlatformError> {
        #[cfg(feature = "gpu")]
        {
            let host_avail = cpu_ram::probe_memory_info()
                .ok()
                .map(|m| m.avail_phys_bytes);
            benchmark_gpu_dx12(adapter, config, host_avail)
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (adapter, config);
            Err(PlatformError::UnsupportedHardware(
                "GPU benchmarking is disabled in CPU-only build (compiled without `gpu` feature)"
                    .to_owned(),
            ))
        }
    }
}
