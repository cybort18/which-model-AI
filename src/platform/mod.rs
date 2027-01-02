//! OS-agnostic hardware discovery traits, micro-benchmark interfaces, and telemetry structs.
//!
//! This module contains **zero** OS-specific or graphics-API-specific types so that Windows
//! (Win32/DXGI/DX12), Linux (`/proc`/`sysfs`/Vulkan), and macOS (`sysctl`/Metal) backends can
//! implement [`HardwareProbe`], [`CpuBackend`], and [`GpuBackend`] without touching `engine`,
//! `registry`, or `output`.
//!
//! # Unit Conventions
//! - All memory capacities, budgets, caches, and working sets are stored as exact `u64` **bytes**
//!   (suffixed `_bytes`).
//! - All memory and interconnect bandwidths are stored as `f64` **decimal GB/s** (`10^9 B/s`,
//!   suffixed `_gb_s`), matching McCalpin STREAM (`stream.c` v5.10), JEDEC/GDDR datasheets, and
//!   `llama-bench` reporting.
//! - All compute throughputs are stored as `f64` **decimal GFLOPS / GOPS** (`10^9 ops/s`,
//!   suffixed `_gflops` / `_gops`).

use serde::{Deserialize, Serialize};
use std::fmt;

/// Decimal gigabyte factor (`10^9`) used for STREAM bandwidth (`GB/s`) and `GFLOPS` (`10^9 FLOP/s`).
pub const DECIMAL_GIGA: f64 = 1_000_000_000.0;

/// Maximum fraction of OS-visible physical RAM conservatively budgeted for CPU-side LLM workloads.
pub const CPU_RAM_BUDGET_FRACTION: f64 = 0.85;

/// Maximum fraction of reconstructed UMA physical memory pool budgeted for combined LLM workloads
/// (prevents OS swap thrashing on APUs/integrated GPUs).
pub const UMA_COMBINED_POOL_FRACTION: f64 = 0.80;

/// Platform-agnostic error returned by hardware probes and micro-benchmark backends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlatformError {
    /// Operating system API query failed.
    ProbeFailed(String),
    /// Micro-benchmark execution failed (e.g., device lost, shader compilation, allocation error).
    BenchmarkFailed(String),
    /// Requested hardware adapter was not found or is unsupported.
    UnsupportedHardware(String),
}

impl fmt::Display for PlatformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ProbeFailed(msg) => write!(f, "hardware probe failed: {msg}"),
            Self::BenchmarkFailed(msg) => write!(f, "benchmark failed: {msg}"),
            Self::UnsupportedHardware(msg) => write!(f, "unsupported hardware: {msg}"),
        }
    }
}

impl std::error::Error for PlatformError {}

/// PCI / silicon vendor classification used for Roofline prefill compute calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Qualcomm,
    Unknown(u32),
}

impl GpuVendor {
    /// Maps standard PCI Vendor IDs to [`GpuVendor`].
    #[must_use]
    pub const fn from_pci_vendor_id(vendor_id: u32) -> Self {
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 | 0x1022 => Self::Amd,
            0x8086 => Self::Intel,
            0x106B => Self::Apple,
            0x5143 | 0x4D4F4351 => Self::Qualcomm,
            other => Self::Unknown(other),
        }
    }

    /// Canonical display name for the vendor.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nvidia => "NVIDIA",
            Self::Amd => "AMD",
            Self::Intel => "Intel",
            Self::Apple => "Apple",
            Self::Qualcomm => "Qualcomm",
            Self::Unknown(_) => "Unknown",
        }
    }
}

/// Physical memory architecture of a GPU adapter.
///
/// Distinguishing [`Discrete`](Self::Discrete) from [`UnifiedUma`](Self::UnifiedUma) is mandatory
/// to avoid double-counting shared system RAM as independent VRAM on APUs/SoCs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuMemoryArchitecture {
    /// Dedicated off-package VRAM (GDDR/HBM) physically separate from host System RAM.
    /// Shared/non-local memory maps over PCIe and MUST NOT be counted as fast local VRAM.
    Discrete,
    /// Integrated GPU / APU / Unified Memory SoC sharing the same physical DRAM controller as CPU.
    /// OS local GPU budgets already fold any BIOS carve-out + shared System RAM together.
    UnifiedUma,
}

/// Empirical compute-architecture class for mapping measured FP32 FMA throughput to real
/// quantized `llama.cpp` prefill throughput (`k_comp_vs_fp32`) and decode efficiency (`eta_bw`).
///
/// Categories are grounded directly in `docs/research_models_and_math.md` §4.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuComputeClass {
    /// NVIDIA Turing/Ampere/Ada/Blackwell with Tensor Cores (`CUDA` / Vulkan `coopmat2`).
    NvidiaTensor,
    /// AMD RDNA 3/4 discrete GPU (dual-issue FP32 / WMMA matrix accelerators).
    AmdRdnaDiscrete,
    /// Intel Arc / Lunar Lake Xe2 with XMX matrix engines (`KHR_coopmat`).
    IntelXmx,
    /// Modern UMA integrated GPU (AMD RDNA 3 780M/8060S, Apple Silicon Metal).
    ModernUmaIgpu,
    /// Legacy non-matrix GPU/iGPU (AMD GCN/Vega, Polaris, Intel Gen11/Iris Xe-LP, NVIDIA Pascal/GTX).
    LegacyNonMatrix,
    /// Conservative fallback for unrecognized discrete GPUs.
    GenericDiscrete,
    /// Conservative fallback for unrecognized integrated GPUs.
    GenericIntegrated,
}

/// Returns `true` if `token` appears in `haystack` bounded by non-alphanumeric ASCII
/// characters (or string edges), preventing e.g. `"T4"` matching `"T400"` or `"RX 560"`
/// matching `"RX 5600"`. `token` must be non-empty ASCII.
fn contains_token(haystack: &str, token: &str) -> bool {
    debug_assert!(token.is_ascii());
    let h = haystack.as_bytes();
    let t = token.as_bytes();
    if t.is_empty() || t.len() > h.len() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(token) {
        let idx = start + rel;
        let end = idx + t.len();
        let left_ok = idx == 0 || !h[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == h.len() || !h[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = end;
    }
    false
}

impl GpuComputeClass {
    /// Infers the most accurate empirical [`GpuComputeClass`] from vendor, memory architecture,
    /// and adapter name string.
    #[must_use]
    pub fn infer(
        vendor: GpuVendor,
        memory_arch: GpuMemoryArchitecture,
        adapter_name: &str,
    ) -> Self {
        let upper = adapter_name.to_ascii_uppercase();

        match vendor {
            GpuVendor::Nvidia => {
                // Check non-matrix Turing entry workstation SKUs (TU117: 0 Tensor Cores) before
                // matching datacenter T4, and handle Pascal/Maxwell/Kepler cleanly.
                if contains_token(&upper, "T400")
                    || contains_token(&upper, "T400E")
                    || contains_token(&upper, "T600")
                    || contains_token(&upper, "T1000")
                    || upper.contains("GTX")
                    || contains_token(&upper, "GT")
                    || contains_token(&upper, "MX")
                    || contains_token(&upper, "920MX")
                    || contains_token(&upper, "930MX")
                    || contains_token(&upper, "940MX")
                    || upper.contains("MX1")
                    || upper.contains("MX2")
                    || upper.contains("MX3")
                    || upper.contains("MX4")
                    || upper.contains("MX5")
                    || upper.contains("PASCAL")
                    || upper.contains("MAXWELL")
                    || upper.contains("QUADRO P")
                    || upper.contains("QUADRO M")
                    || upper.contains("QUADRO K")
                    || upper.contains("TESLA P")
                    || upper.contains("TESLA M")
                    || upper.contains("TESLA K")
                    || (upper.contains("TITAN X") && !upper.contains("RTX"))
                {
                    Self::LegacyNonMatrix
                } else if upper.contains("RTX")
                    || upper.contains("TITAN V")
                    || contains_token(&upper, "V100")
                    || contains_token(&upper, "GV100")
                    || contains_token(&upper, "A100")
                    || contains_token(&upper, "A800")
                    || contains_token(&upper, "H100")
                    || contains_token(&upper, "H200")
                    || contains_token(&upper, "H800")
                    || contains_token(&upper, "GH200")
                    || contains_token(&upper, "H20")
                    || contains_token(&upper, "B100")
                    || contains_token(&upper, "B200")
                    || contains_token(&upper, "GB200")
                    || contains_token(&upper, "L40")
                    || contains_token(&upper, "L40S")
                    || contains_token(&upper, "L20")
                    || contains_token(&upper, "L4")
                    || contains_token(&upper, "L2")
                    || contains_token(&upper, "T4")
                    || contains_token(&upper, "A6000")
                    || contains_token(&upper, "A5000")
                    || contains_token(&upper, "A4000")
                    || contains_token(&upper, "A2000")
                    || contains_token(&upper, "A40")
                    || contains_token(&upper, "A30")
                    || contains_token(&upper, "A16")
                    || contains_token(&upper, "A10")
                    || contains_token(&upper, "A10G")
                    || contains_token(&upper, "A2")
                {
                    Self::NvidiaTensor
                } else {
                    match memory_arch {
                        GpuMemoryArchitecture::Discrete => Self::GenericDiscrete,
                        GpuMemoryArchitecture::UnifiedUma => Self::ModernUmaIgpu,
                    }
                }
            }
            GpuVendor::Amd => match memory_arch {
                GpuMemoryArchitecture::Discrete => {
                    if upper.contains("RX 7")
                        || upper.contains("RX 8")
                        || upper.contains("RX 9")
                        || upper.contains("W7")
                        || contains_token(&upper, "R9700")
                        || upper.contains("RDNA 3")
                        || upper.contains("RDNA 4")
                    {
                        Self::AmdRdnaDiscrete
                    } else if upper.contains("VEGA")
                        || upper.contains("RADEON VII")
                        || upper.contains("POLARIS")
                        || upper.contains("RX 4")
                        || contains_token(&upper, "RX 550")
                        || contains_token(&upper, "RX 550X")
                        || contains_token(&upper, "RX 560")
                        || contains_token(&upper, "RX 560X")
                        || contains_token(&upper, "RX 570")
                        || contains_token(&upper, "RX 570X")
                        || contains_token(&upper, "RX 580")
                        || contains_token(&upper, "RX 580X")
                        || contains_token(&upper, "RX 590")
                        || contains_token(&upper, "RX 590X")
                        // RDNA 1 (Navi 10/14) lacks WMMA matrix accelerators.
                        || upper.contains("RX 5300")
                        || upper.contains("RX 5500")
                        || upper.contains("RX 5600")
                        || upper.contains("RX 5700")
                        || upper.contains("R9 ")
                        || upper.contains("R7 ")
                    {
                        Self::LegacyNonMatrix
                    } else {
                        Self::GenericDiscrete
                    }
                }
                GpuMemoryArchitecture::UnifiedUma => {
                    if upper.contains("780M")
                        || upper.contains("760M")
                        || upper.contains("740M")
                        || upper.contains("840M")
                        || upper.contains("860M")
                        || upper.contains("880M")
                        || upper.contains("890M")
                        || upper.contains("8040S")
                        || upper.contains("8050S")
                        || upper.contains("8060S")
                        // Note: 680M/660M (RDNA 2) lack WMMA; retained here pending llama-bench data.
                        || upper.contains("680M")
                        || upper.contains("660M")
                        || upper.contains("RDNA")
                    {
                        Self::ModernUmaIgpu
                    } else {
                        // Vega / GCN APUs (e.g., Ryzen 3 5300U / Ryzen 5 7530U "AMD Radeon(TM) Graphics")
                        Self::LegacyNonMatrix
                    }
                }
            },
            GpuVendor::Intel => {
                let has_explicit_xmx_sku = upper.contains("140V")
                    || upper.contains("130V")
                    || upper.contains("140T")
                    || upper.contains("130T")
                    || contains_token(&upper, "B580")
                    || contains_token(&upper, "B570")
                    || upper.contains("A770")
                    || upper.contains("A750")
                    || upper.contains("A730M")
                    || upper.contains("A580")
                    || upper.contains("A550M")
                    || upper.contains("A380")
                    || upper.contains("A370M")
                    || upper.contains("A350M")
                    || upper.contains("A310")
                    || contains_token(&upper, "XMX");
                let has_arc_token = contains_token(&upper, "ARC");

                if has_explicit_xmx_sku
                    || (memory_arch == GpuMemoryArchitecture::Discrete && has_arc_token)
                {
                    Self::IntelXmx
                } else if has_arc_token && memory_arch == GpuMemoryArchitecture::UnifiedUma {
                    // Meteor Lake Xe-LPG ("Intel(R) Arc(TM) Graphics") uses DP4a without XMX.
                    Self::GenericIntegrated
                } else if upper.contains("IRIS")
                    || upper.contains("UHD")
                    || upper.contains("HD GRAPHICS")
                {
                    Self::LegacyNonMatrix
                } else {
                    match memory_arch {
                        GpuMemoryArchitecture::Discrete => Self::GenericDiscrete,
                        GpuMemoryArchitecture::UnifiedUma => Self::GenericIntegrated,
                    }
                }
            }
            GpuVendor::Apple => Self::ModernUmaIgpu,
            GpuVendor::Qualcomm | GpuVendor::Unknown(_) => match memory_arch {
                GpuMemoryArchitecture::Discrete => Self::GenericDiscrete,
                GpuMemoryArchitecture::UnifiedUma => Self::GenericIntegrated,
            },
        }
    }
}

/// CPU topology, cache, and SIMD capability metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuInfo {
    /// Human-readable processor model string.
    pub brand: String,
    /// Number of physical CPU cores.
    pub physical_cores: u32,
    /// Number of Performance cores (P-cores; equals `physical_cores` on homogeneous CPUs).
    /// Used as STREAM / inference worker count to avoid Intel hybrid E-core barrier stalls.
    pub p_cores: u32,
    /// Number of Efficiency cores (E-cores; `0` on homogeneous CPUs).
    pub e_cores: u32,
    /// Number of OS-visible logical hardware threads.
    pub logical_threads: u32,
    /// Total Last-Level (L3) cache size across all CCDs/CCXs in **bytes** (STREAM arrays use `>= 4x LLC`).
    pub l3_cache_bytes: u64,
    /// x86-64 AVX2 support.
    pub has_avx2: bool,
    /// x86-64 FMA3 support.
    pub has_fma: bool,
    /// x86-64 AVX-512F support.
    pub has_avx512: bool,
    /// x86-64 AVX-VNNI or AVX-512 VNNI support.
    pub has_vnni: bool,
    /// ARM64 NEON / dotprod support.
    pub has_neon: bool,
}

impl CpuInfo {
    /// Preferred worker thread count for bandwidth & compute micro-benchmarks (physical P-cores,
    /// avoiding SMT sibling contention and Intel E-core OpenMP/barrier stalls per `llama.cpp#32147`).
    #[must_use]
    pub const fn preferred_bench_threads(&self) -> u32 {
        if self.p_cores > 0 {
            self.p_cores
        } else if self.physical_cores > 0 {
            self.physical_cores
        } else if self.logical_threads > 0 {
            self.logical_threads
        } else {
            1
        }
    }
}

/// Host physical RAM telemetry in exact **bytes**.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryInfo {
    /// OS-visible total physical RAM in **bytes** (on Windows, `MEMORYSTATUSEX.ullTotalPhys`,
    /// which already excludes BIOS UMA carve-out).
    pub total_phys_bytes: u64,
    /// Immediately available physical RAM in **bytes** (on Windows, `MEMORYSTATUSEX.ullAvailPhys`).
    pub avail_phys_bytes: u64,
}

/// Hardware GPU adapter telemetry in exact **bytes** (software/WARP adapters excluded).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuAdapterInfo {
    /// Opaque platform-unique adapter identifier (e.g., DXGI LUID hex string, PCI bus address).
    pub id: String,
    /// Optional OS adapter LUID `(high_part, low_part)` on Windows DXGI for exact 1-to-1
    /// matching between DXGI telemetry and `wgpu` DX12 HAL adapters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_luid: Option<(i32, u32)>,
    /// Human-readable GPU adapter description.
    pub name: String,
    /// Normalized silicon vendor.
    pub vendor: GpuVendor,
    /// Raw PCI vendor ID.
    pub vendor_id: u32,
    /// Raw PCI device ID.
    pub device_id: u32,
    /// Discrete GDDR/HBM vs Unified UMA shared DRAM architecture.
    pub memory_arch: GpuMemoryArchitecture,
    /// Empirical compute calibration class.
    pub compute_class: GpuComputeClass,
    /// Dedicated video memory in **bytes** (`DedicatedVideoMemory`; BIOS carve-out on UMA APUs).
    pub dedicated_vram_bytes: u64,
    /// Shared host system memory mapped to GPU in **bytes** (`SharedSystemMemory`).
    /// Never added to host RAM!
    pub shared_system_memory_bytes: u64,
    /// Dynamic OS local video memory budget in **bytes** (`QueryVideoMemoryInfo(LOCAL).Budget`).
    /// Set to `0` if the OS/driver does not expose dynamic budgets.
    pub local_budget_bytes: u64,
    /// Currently resident local video memory usage in **bytes** (`QueryVideoMemoryInfo(LOCAL).CurrentUsage`).
    pub local_current_usage_bytes: u64,
    /// Dynamic OS non-local video memory budget in **bytes** (`QueryVideoMemoryInfo(NON_LOCAL).Budget`).
    /// Always `0` on UMA adapters.
    pub non_local_budget_bytes: u64,
    /// True if the OS identifies this adapter as the high-performance preferred GPU.
    pub is_high_performance_preferred: bool,
}

impl GpuAdapterInfo {
    /// Returns the usable local GPU memory budget in **bytes** for LLM allocation.
    ///
    /// - Uses `local_budget_bytes - local_current_usage_bytes` when live OS budget telemetry is available.
    /// - On [`GpuMemoryArchitecture::Discrete`], falls back to `dedicated_vram_bytes` (never adding
    ///   `shared_system_memory_bytes`, which spills over PCIe).
    /// - On [`GpuMemoryArchitecture::UnifiedUma`], falls back to
    ///   `dedicated_vram_bytes + shared_system_memory_bytes - local_current_usage_bytes`
    ///   (which callers still cap against physical host RAM availability via [`MemoryPoolAccounting`]).
    #[must_use]
    pub const fn usable_local_vram_bytes(&self) -> u64 {
        if self.local_budget_bytes > 0 {
            self.local_budget_bytes
                .saturating_sub(self.local_current_usage_bytes)
        } else {
            match self.memory_arch {
                GpuMemoryArchitecture::Discrete => self.dedicated_vram_bytes,
                GpuMemoryArchitecture::UnifiedUma => self
                    .dedicated_vram_bytes
                    .saturating_add(self.shared_system_memory_bytes)
                    .saturating_sub(self.local_current_usage_bytes),
            }
        }
    }

    /// Returns the nominal hardware local VRAM ceiling in **bytes** (before subtracting current desktop usage).
    #[must_use]
    pub const fn nominal_local_vram_bytes(&self) -> u64 {
        match self.memory_arch {
            GpuMemoryArchitecture::Discrete => self.dedicated_vram_bytes,
            GpuMemoryArchitecture::UnifiedUma => {
                if self.local_budget_bytes > 0 {
                    self.local_budget_bytes
                } else {
                    self.dedicated_vram_bytes
                        .saturating_add(self.shared_system_memory_bytes)
                }
            }
        }
    }
}

/// Complete probed hardware inventory of a machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemHardwareInfo {
    /// Probed CPU capabilities and topology.
    pub cpu: CpuInfo,
    /// Probed host system memory.
    pub memory: MemoryInfo,
    /// Hardware GPUs discovered on the system (software/WARP adapters strictly excluded).
    pub gpus: Vec<GpuAdapterInfo>,
}

/// Anti-double-counting physical & usable memory accounting for a system + optional active GPU.
///
/// Implements the verified WDDM / UMA / Discrete rules in `docs/research_windows_hw.md` §3.1:
/// - **UMA / iGPU**: `total_physical_pool_bytes = total_phys_bytes + dedicated_vram_bytes`
///   (reconstructs installed DRAM without double-counting `shared_system_memory_bytes` or
///   `local_budget_bytes`). `gpu_usable_vram_bytes` is bounded by both the OS `LOCAL` budget and
///   the physical pool's available ceiling.
/// - **Discrete GPU**: `total_physical_pool_bytes = total_phys_bytes + dedicated_vram_bytes`
///   (strictly excluding `shared_system_memory_bytes`). `combined_usable_bytes` equals
///   `gpu_usable_vram_bytes + cpu_usable_ram_bytes` for explicit `-ngl` hybrid offload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPoolAccounting {
    /// Active GPU memory architecture (`None` in CPU-only mode).
    pub gpu_memory_arch: Option<GpuMemoryArchitecture>,
    /// True physical memory pool in **bytes** without any UMA/shared double-counting.
    pub total_physical_pool_bytes: u64,
    /// Usable local VRAM (dGPU) or WDDM UMA GPU budget (iGPU) in **bytes** (`0` in CPU-only mode).
    pub gpu_usable_vram_bytes: u64,
    /// Usable host System RAM for CPU-side execution in **bytes**.
    pub cpu_usable_ram_bytes: u64,
    /// Combined usable memory ceiling in **bytes** for the machine:
    /// - Discrete GPU: `gpu_usable_vram_bytes + cpu_usable_ram_bytes` (hybrid VRAM + RAM pool)
    /// - Unified UMA: `min(80% * total_physical_pool, avail_phys + dedicated_carveout)` (shared pool)
    /// - CPU-only: `cpu_usable_ram_bytes`
    pub combined_usable_bytes: u64,
    /// Windows WDDM Shared GPU Memory spill pool in **bytes** on discrete GPUs (`0` on UMA/CPU).
    /// Tracked strictly for spill-risk warnings; NEVER added to usable VRAM or total memory.
    pub wddm_shared_spill_pool_bytes: u64,
}

impl SystemHardwareInfo {
    /// Selects the preferred GPU index (preferring `is_high_performance_preferred`, then
    /// discrete over UMA, then largest usable local VRAM).
    #[must_use]
    pub fn preferred_gpu_index(&self) -> Option<usize> {
        if self.gpus.is_empty() {
            return None;
        }
        self.gpus
            .iter()
            .enumerate()
            .max_by_key(|(_, gpu)| {
                let is_discrete = matches!(gpu.memory_arch, GpuMemoryArchitecture::Discrete);
                (
                    gpu.is_high_performance_preferred,
                    is_discrete,
                    gpu.usable_local_vram_bytes(),
                )
            })
            .map(|(idx, _)| idx)
    }

    /// Computes exact anti-double-counting [`MemoryPoolAccounting`] for either the specified GPU
    /// index or CPU-only mode (`gpu_index == None` or out of bounds).
    #[must_use]
    pub fn memory_accounting(&self, gpu_index: Option<usize>) -> MemoryPoolAccounting {
        let cpu_cap_fraction =
            ((self.memory.total_phys_bytes as f64) * CPU_RAM_BUDGET_FRACTION).floor() as u64;
        let cpu_usable_ram_bytes = cpu_cap_fraction.min(self.memory.avail_phys_bytes);

        let Some(gpu) = gpu_index.and_then(|idx| self.gpus.get(idx)) else {
            return MemoryPoolAccounting {
                gpu_memory_arch: None,
                total_physical_pool_bytes: self.memory.total_phys_bytes,
                gpu_usable_vram_bytes: 0,
                cpu_usable_ram_bytes,
                combined_usable_bytes: cpu_usable_ram_bytes,
                wddm_shared_spill_pool_bytes: 0,
            };
        };

        match gpu.memory_arch {
            GpuMemoryArchitecture::UnifiedUma => {
                // Reconstruct total physical DRAM (OS-visible RAM + BIOS UMA carve-out).
                // NEVER add `local_budget_bytes` or `shared_system_memory_bytes`!
                let total_physical_pool_bytes = self
                    .memory
                    .total_phys_bytes
                    .saturating_add(gpu.dedicated_vram_bytes);
                let pool_fraction_cap = ((total_physical_pool_bytes as f64)
                    * UMA_COMBINED_POOL_FRACTION)
                    .floor() as u64;
                let avail_plus_carveout = self
                    .memory
                    .avail_phys_bytes
                    .saturating_add(gpu.dedicated_vram_bytes);
                let combined_usable_bytes = pool_fraction_cap.min(avail_plus_carveout);

                // GPU usable budget cannot exceed the shared physical pool's available headroom,
                // and CPU usable RAM must likewise stay within `combined_usable_bytes`.
                let gpu_usable_vram_bytes =
                    gpu.usable_local_vram_bytes().min(combined_usable_bytes);
                let cpu_usable_ram_bytes = cpu_usable_ram_bytes.min(combined_usable_bytes);

                MemoryPoolAccounting {
                    gpu_memory_arch: Some(GpuMemoryArchitecture::UnifiedUma),
                    total_physical_pool_bytes,
                    gpu_usable_vram_bytes,
                    cpu_usable_ram_bytes,
                    combined_usable_bytes,
                    wddm_shared_spill_pool_bytes: 0,
                }
            }
            GpuMemoryArchitecture::Discrete => {
                let total_physical_pool_bytes = self
                    .memory
                    .total_phys_bytes
                    .saturating_add(gpu.dedicated_vram_bytes);
                let gpu_usable_vram_bytes = gpu.usable_local_vram_bytes();
                let combined_usable_bytes =
                    gpu_usable_vram_bytes.saturating_add(cpu_usable_ram_bytes);
                let wddm_shared_spill_pool_bytes = if gpu.non_local_budget_bytes > 0 {
                    gpu.non_local_budget_bytes
                } else {
                    gpu.shared_system_memory_bytes
                };

                MemoryPoolAccounting {
                    gpu_memory_arch: Some(GpuMemoryArchitecture::Discrete),
                    total_physical_pool_bytes,
                    gpu_usable_vram_bytes,
                    cpu_usable_ram_bytes,
                    combined_usable_bytes,
                    wddm_shared_spill_pool_bytes,
                }
            }
        }
    }
}

/// Benchmark duration / thoroughness preset shared across CPU and GPU backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BenchMode {
    /// Fast screening run (~2 s sustained compute window).
    Quick,
    /// Default balanced run (~6 s sustained compute window for thermal stability `tau`).
    #[default]
    Standard,
    /// Extended thermal soak run (~45 s sustained compute window for thin-and-light laptops).
    Soak,
}

impl BenchMode {
    /// Sustained compute measurement window in milliseconds for this preset.
    #[must_use]
    pub const fn sustained_window_ms(self) -> u32 {
        match self {
            Self::Quick => 2_000,
            Self::Standard => 6_000,
            Self::Soak => 45_000,
        }
    }

    /// Warmup duration in milliseconds to reach turbo boost clocks before burst measurement.
    #[must_use]
    pub const fn warmup_ms(self) -> u32 {
        match self {
            Self::Quick => 800,
            Self::Standard => 1_000,
            Self::Soak => 1_200,
        }
    }

    /// Number of timed STREAM Triad passes (excluding warmup iteration 0).
    #[must_use]
    pub const fn stream_iterations(self) -> u32 {
        match self {
            Self::Quick => 5,
            Self::Standard => 7,
            Self::Soak => 15,
        }
    }
}

/// Configuration for CPU STREAM-Triad memory bandwidth and compute micro-benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuBenchConfig {
    /// Duration / thoroughness preset (`Quick`, `Standard`, `Soak`).
    pub mode: BenchMode,
    /// Minimum single-array size in **bytes** (effective size targets `max(min_array_bytes, 4 * L3)`,
    /// safely capped within `min(25% avail_phys, 2048 MiB)` total working set).
    pub min_array_bytes: u64,
    /// Number of timed STREAM Triad passes (excluding iteration 0 warmup).
    pub stream_iterations: u32,
    /// Warmup duration in milliseconds before recording burst peak.
    pub warmup_ms: u32,
    /// Sustained compute measurement window in milliseconds for thermal stability `tau`.
    pub sustained_ms: u32,
    /// Target duration in milliseconds per individual compute sample slice.
    pub compute_target_ms: u32,
}

impl CpuBenchConfig {
    /// Constructs a [`CpuBenchConfig`] tuned for the given [`BenchMode`].
    #[must_use]
    pub const fn for_mode(mode: BenchMode) -> Self {
        Self {
            mode,
            min_array_bytes: 32 * 1024 * 1024, // 32 MiB floor per `docs/research_models_and_math.md` §1.1
            stream_iterations: mode.stream_iterations(),
            warmup_ms: mode.warmup_ms(),
            sustained_ms: mode.sustained_window_ms(),
            compute_target_ms: 250,
        }
    }
}

impl Default for CpuBenchConfig {
    fn default() -> Self {
        Self::for_mode(BenchMode::Standard)
    }
}

/// Configuration for GPU VRAM STREAM-Triad, FP32 FMA compute, and PCIe transfer micro-benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuBenchConfig {
    /// Duration / thoroughness preset (`Quick`, `Standard`, `Soak`).
    pub mode: BenchMode,
    /// Desired single-buffer size in **bytes** to bypass 64–72 MiB GPU L2/Infinity Cache
    /// (clamped by backend to `<= min(25% of LOCAL.Budget, max_storage_buffer_binding_size, 256 MiB)`).
    pub target_buffer_bytes: u64,
    /// Target wall-clock duration per individual GPU submission chunk in milliseconds.
    /// Kept strictly `<= 50 ms` to stay 40x below Windows WDDM's 2-second `TdrDelay`.
    pub target_chunk_ms: u32,
    /// Number of warmup passes discarded before timing (ramps GPU clocks `P8 -> P0`).
    pub warmup_passes: u32,
    /// Number of timed passes (median taken for bandwidth stability).
    pub timed_passes: u32,
    /// Sustained GPU compute measurement window in milliseconds for thermal stability `tau`.
    pub sustained_ms: u32,
    /// Size in **bytes** for PCIe H2D/D2H staging copy benchmark (Discrete GPUs only).
    pub pcie_transfer_bytes: u64,
}

impl GpuBenchConfig {
    /// Constructs a [`GpuBenchConfig`] tuned for the given [`BenchMode`].
    #[must_use]
    pub const fn for_mode(mode: BenchMode) -> Self {
        let (warmup_passes, timed_passes, sustained_ms) = match mode {
            BenchMode::Quick => (2, 5, 800),
            BenchMode::Standard => (2, 7, 2_500),
            BenchMode::Soak => (3, 11, 15_000),
        };
        Self {
            mode,
            target_buffer_bytes: 192 * 1024 * 1024, // 192 MiB >= 2.6x RTX 4090 72 MiB L2
            target_chunk_ms: 35,                    // well below 2,000 ms WDDM TDR limit
            warmup_passes,
            timed_passes,
            sustained_ms,
            pcie_transfer_bytes: 64 * 1024 * 1024,
        }
    }
}

impl Default for GpuBenchConfig {
    fn default() -> Self {
        Self::for_mode(BenchMode::Standard)
    }
}

/// Measured CPU micro-benchmark results.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CpuBenchmarkResult {
    /// Measured sustainable System RAM STREAM Triad bandwidth in **decimal GB/s** (`10^9 B/s`).
    /// Feeds `roofline.rs` directly with `eta_bw = 0.80`.
    pub ram_bandwidth_gb_s: f64,
    /// Optional diagnostic read-only streaming bandwidth in **decimal GB/s** (`10^9 B/s`).
    pub ram_read_bandwidth_gb_s: Option<f64>,
    /// Measured multi-threaded CPU FP32 FMA throughput (burst peak) in **GFLOPS** (`10^9 FLOP/s`).
    /// Sustained throughput equals `fp32_gflops * thermal_stability_ratio.unwrap_or(1.0)`.
    pub fp32_gflops: f64,
    /// Optional directly measured multi-threaded CPU INT8/Q4 dot-product throughput (burst peak)
    /// in **GOPS** (`10^9 OP/s`). When present and positive, preferred over `fp32_gflops * k_comp`.
    pub int8_gops: Option<f64>,
    /// Optional sustained-vs-burst compute stability ratio `tau` clamped to `[0.25, 1.0]`.
    pub thermal_stability_ratio: Option<f64>,
    /// Number of worker threads used (normally `CpuInfo::preferred_bench_threads()`).
    pub threads_used: u32,
    /// Total STREAM Triad working set across all 3 arrays in **bytes** (`3 * array_bytes`).
    pub working_set_bytes: u64,
    /// Whether each single STREAM array met McCalpin's `>= 4 * L3` cache-bypass target
    /// (`None` in legacy JSON reports emitted before this field existed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bypasses_l3_per_array: Option<bool>,
}

impl CpuBenchmarkResult {
    /// Returns measured RAM bandwidth converted to **bytes per second** (`0.0` if non-finite or `<= 0`).
    #[must_use]
    pub fn ram_bandwidth_bytes_per_sec(&self) -> f64 {
        sanitize_positive(self.ram_bandwidth_gb_s) * DECIMAL_GIGA
    }

    /// Returns measured FP32 throughput converted to **FLOPs per second** (`0.0` if non-finite or `<= 0`).
    #[must_use]
    pub fn fp32_flops_per_sec(&self) -> f64 {
        sanitize_positive(self.fp32_gflops) * DECIMAL_GIGA
    }

    /// Returns optional measured INT8 dot-product throughput in **OPs per second**.
    #[must_use]
    pub fn int8_ops_per_sec(&self) -> Option<f64> {
        self.int8_gops
            .map(sanitize_positive)
            .filter(|&v| v > 0.0)
            .map(|v| v * DECIMAL_GIGA)
    }

    /// Sustained FP32 throughput in **GFLOPS** after applying `thermal_stability_ratio`.
    #[must_use]
    pub fn sustained_fp32_gflops(&self) -> f64 {
        let tau = self
            .thermal_stability_ratio
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.min(1.0))
            .unwrap_or(1.0);
        sanitize_positive(self.fp32_gflops) * tau
    }
}

/// Measured GPU micro-benchmark results for a single hardware adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuBenchmarkResult {
    /// Matching [`GpuAdapterInfo::id`].
    pub adapter_id: String,
    /// Measured sustainable GPU memory STREAM Triad bandwidth in **decimal GB/s** (`10^9 B/s`).
    pub vram_bandwidth_gb_s: f64,
    /// Measured GPU FP32 FMA compute throughput in **GFLOPS** (`10^9 FLOP/s`).
    pub fp32_gflops: f64,
    /// Optional measured Host-to-Device transfer bandwidth in **decimal GB/s** (`10^9 B/s`).
    pub pcie_h2d_gb_s: Option<f64>,
    /// Optional measured Device-to-Host transfer bandwidth in **decimal GB/s** (`10^9 B/s`).
    pub pcie_d2h_gb_s: Option<f64>,
    /// Single buffer size in **bytes** used during the VRAM STREAM Triad pass.
    pub buffer_size_bytes: u64,
    /// Optional sustained-vs-peak throughput ratio (`(0.0, 1.0]`) observed across timed passes.
    pub thermal_stability_ratio: Option<f64>,
}

impl GpuBenchmarkResult {
    /// Returns measured VRAM/UMA GPU bandwidth in **bytes per second** (`0.0` if non-finite or `<= 0`).
    #[must_use]
    pub fn vram_bandwidth_bytes_per_sec(&self) -> f64 {
        sanitize_positive(self.vram_bandwidth_gb_s) * DECIMAL_GIGA
    }

    /// Returns measured GPU FP32 throughput in **FLOPs per second** (`0.0` if non-finite or `<= 0`).
    #[must_use]
    pub fn fp32_flops_per_sec(&self) -> f64 {
        sanitize_positive(self.fp32_gflops) * DECIMAL_GIGA
    }

    /// Sustained GPU FP32 throughput in **GFLOPS** after applying `thermal_stability_ratio`.
    #[must_use]
    pub fn sustained_fp32_gflops(&self) -> f64 {
        let tau = self
            .thermal_stability_ratio
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v.min(1.0))
            .unwrap_or(1.0);
        sanitize_positive(self.fp32_gflops) * tau
    }

    /// Returns effective unidirectional PCIe bandwidth in **decimal GB/s** if measured.
    #[must_use]
    pub fn pcie_unidirectional_gb_s(&self) -> Option<f64> {
        let h2d = self
            .pcie_h2d_gb_s
            .map(sanitize_positive)
            .filter(|&v| v > 0.0);
        let d2h = self
            .pcie_d2h_gb_s
            .map(sanitize_positive)
            .filter(|&v| v > 0.0);
        match (h2d, d2h) {
            (Some(h), Some(d)) => Some(0.5 * (h + d)),
            (Some(h), None) => Some(h),
            (None, Some(d)) => Some(d),
            (None, None) => None,
        }
    }
}

/// Complete serializable snapshot of hardware telemetry plus measured CPU & GPU benchmarks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SystemBenchmarkSnapshot {
    /// Probed system hardware inventory.
    pub hardware: SystemHardwareInfo,
    /// Measured CPU memory & compute benchmark results.
    pub cpu_bench: CpuBenchmarkResult,
    /// Measured GPU benchmark results keyed by `adapter_id` matching `hardware.gpus`.
    pub gpu_benches: Vec<GpuBenchmarkResult>,
}

impl SystemBenchmarkSnapshot {
    /// Looks up the benchmark result matching a specific GPU adapter in `hardware.gpus`.
    #[must_use]
    pub fn gpu_bench_for(&self, adapter_id: &str) -> Option<&GpuBenchmarkResult> {
        self.gpu_benches
            .iter()
            .find(|bench| bench.adapter_id == adapter_id)
    }

    /// Returns the preferred `(gpu_index, &GpuAdapterInfo, &GpuBenchmarkResult)` if a benchmarked
    /// hardware GPU is available.
    #[must_use]
    pub fn preferred_benchmarked_gpu(
        &self,
    ) -> Option<(usize, &GpuAdapterInfo, &GpuBenchmarkResult)> {
        if let Some(pref_idx) = self.hardware.preferred_gpu_index()
            && let Some(gpu) = self.hardware.gpus.get(pref_idx)
            && let Some(bench) = self.gpu_bench_for(&gpu.id)
        {
            return Some((pref_idx, gpu, bench));
        }
        self.hardware
            .gpus
            .iter()
            .enumerate()
            .find_map(|(idx, gpu)| self.gpu_bench_for(&gpu.id).map(|bench| (idx, gpu, bench)))
    }
}

/// OS-agnostic hardware discovery interface.
///
/// Parses a canonical `"luid:HHHHHHHH:LLLLLLLL"` adapter ID back into `(HighPart, LowPart)`.
#[must_use]
pub fn parse_luid_id(id: &str) -> Option<(i32, u32)> {
    let rest = id.strip_prefix("luid:")?;
    let (hi_hex, lo_hex) = rest.split_once(':')?;
    if hi_hex.len() != 8 || lo_hex.len() != 8 {
        return None;
    }
    let hi = u32::from_str_radix(hi_hex, 16).ok()? as i32;
    let lo = u32::from_str_radix(lo_hex, 16).ok()?;
    Some((hi, lo))
}

/// Implementations live in OS-specific submodules (`platform::windows`, `platform::linux`;
/// future `platform::macos` backend).
pub trait HardwareProbe {
    /// Queries CPU model, physical core count, logical thread count, L3 cache size, and SIMD flags.
    fn probe_cpu(&self) -> Result<CpuInfo, PlatformError>;

    /// Queries OS-visible total and available physical RAM in exact bytes.
    fn probe_memory(&self) -> Result<MemoryInfo, PlatformError>;

    /// Enumerates hardware GPU adapters, strictly excluding software/WARP/llvmpipe/SwiftShader rasterizers.
    fn probe_gpus(&self) -> Result<Vec<GpuAdapterInfo>, PlatformError>;

    /// Probes the complete system hardware inventory.
    fn probe_system(&self) -> Result<SystemHardwareInfo, PlatformError> {
        let cpu = self.probe_cpu()?;
        let memory = self.probe_memory()?;
        let gpus = self.probe_gpus()?;
        Ok(SystemHardwareInfo { cpu, memory, gpus })
    }
}

/// OS-agnostic CPU memory-bandwidth and compute micro-benchmark interface.
pub trait CpuBackend {
    /// Runs cache-busting STREAM Triad (`>= 4x LLC` per array) and multi-threaded compute benchmarks.
    fn benchmark_cpu(
        &self,
        cpu: &CpuInfo,
        memory: &MemoryInfo,
        config: &CpuBenchConfig,
    ) -> Result<CpuBenchmarkResult, PlatformError>;
}

/// OS-agnostic GPU memory-bandwidth, compute, and host-transfer micro-benchmark interface.
pub trait GpuBackend {
    /// Runs cache-busting VRAM STREAM Triad, chunked FP32 FMA compute (TDR-safe), and PCIe transfer
    /// benchmarks on the specified hardware GPU adapter.
    fn benchmark_gpu(
        &self,
        adapter: &GpuAdapterInfo,
        config: &GpuBenchConfig,
    ) -> Result<GpuBenchmarkResult, PlatformError>;
}

#[inline]
fn sanitize_positive(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

pub mod x86_cpuid;

#[cfg(target_os = "windows")]
pub mod windows;

#[cfg(any(target_os = "linux", test))]
pub mod linux;
