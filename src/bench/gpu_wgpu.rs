//! Cross-platform (`wgpu 31.0.1`) GPU micro-benchmark engine (Windows DX12 + Linux Vulkan):
//! - Windows: explicit [`wgpu::Dx12Compiler::Fxc`] (`d3dcompiler_47.dll`, inbox on Windows 10/11)
//!   and exact DXGI <-> `wgpu` adapter LUID matching via `adapter.as_hal::<wgpu::hal::api::Dx12>()`.
//! - Linux: Vulkan backend with PCI bus ID (`pci:<bus>`) and ordinal (`vk:<ord>:<vendor>:<device>`)
//!   adapter matching, plus software rasterizer exclusion (`llvmpipe`/`lavapipe`/`swiftshader`).
//! - Cache-busting `vec4<f32>` STREAM Triad VRAM/UMA bandwidth benchmark (`16 MiB`–`256 MiB`,
//!   targeting `>= 192 MiB` on dGPUs to bypass 64–72 MiB L2/Infinity Cache while clamping safely
//!   within local VRAM budget, hardware storage limits, and UMA free host RAM).
//! - Register-tiled FP32 `mad` compute benchmark (seeded from packed Q4 `u32` nibbles outside
//!   the timed loop to defeat constant-folding) with adaptive
//!   pilot calibration keeping every `queue.submit()` chunk `< 50 ms` (well below Windows WDDM's
//!   2-second `TdrDelay`), plus warmup (`P8 -> P0`) and burst-vs-sustained thermal `tau`.
//! - PCIe H2D / D2H staging-buffer transfer probe on `Discrete` GPUs (skipped cleanly on `UnifiedUma`).
//! - Full panic containment (`catch_unwind`) + `wgpu` error-scope handling so broken drivers or
//!   headless/CPU-only environments degrade cleanly to CPU-only mode.

use super::median;
use crate::bench::cpu_compute::compute_thermal_tau;
use crate::platform::{
    DECIMAL_GIGA, GpuAdapterInfo, GpuBenchConfig, GpuBenchmarkResult, GpuMemoryArchitecture,
    PlatformError,
};
use bytemuck::{Pod, Zeroable};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

const MIB: u64 = 1024 * 1024;

/// Minimum single-buffer size floor (`16 MiB`) for GPU bandwidth benchmarking when VRAM allows.
pub const GPU_BW_MIN_BUFFER_BYTES: u64 = 16 * MIB;
/// Maximum single-buffer size cap (`256 MiB`) for GPU bandwidth benchmarking.
pub const GPU_BW_MAX_BUFFER_BYTES: u64 = 256 * MIB;
/// Maximum safe target chunk duration in milliseconds (strictly `< 50 ms`, >40x below 2 s TDR).
pub const GPU_TDR_MAX_TARGET_CHUNK_MS: u32 = 45;
/// Minimum target chunk duration in milliseconds so submit/poll overhead stays negligible.
pub const GPU_TDR_MIN_TARGET_CHUNK_MS: u32 = 10;
/// Hard per-submission poll timeout preventing indefinite hangs on driver reset.
const GPU_POLL_TIMEOUT: Duration = Duration::from_secs(5);

/// Workgroup size shared by both `bandwidth.wgsl` and `compute_gemm.wgsl`.
const WORKGROUP_SIZE: u32 = 256;
/// Maximum DX12 1D workgroups per dimension (`D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION`).
const MAX_WORKGROUPS_1D: u32 = 65_535;

/// Number of compute workgroups launched by `compute_gemm.wgsl` (`1024 * 256 = 262,144` threads;
/// `4.0 MiB` output buffer, saturating up to 128 SMs on RTX 4090 while staying tiny on APUs).
pub const COMPUTE_WORKGROUPS: u32 = 1_024;
/// Total GPU compute threads (`262,144`).
pub const COMPUTE_THREADS: u64 = (COMPUTE_WORKGROUPS as u64) * (WORKGROUP_SIZE as u64);
/// Exact FLOPs executed per thread per outer loop iteration in `compute_gemm.wgsl`:
/// `4 steps * 8 vec4<f32> * 4 lanes * 2 FLOPs/FMA = 256` FLOPs.
pub const COMPUTE_FLOPS_PER_THREAD_ITER: u64 = 256;

const BANDWIDTH_WGSL: &str = include_str!("shaders/bandwidth.wgsl");
const COMPUTE_GEMM_WGSL: &str = include_str!("shaders/compute_gemm.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TriadParams {
    num_vec4: u32,
    stride: u32,
    scalar: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ComputeParams {
    iters: u32,
    q4_mask: u32,
    _pad0: u32,
    _pad1: u32,
}

/// Parses a canonical `"luid:HHHHHHHH:LLLLLLLL"` adapter ID back into `(HighPart, LowPart)`.
fn parse_luid_id(id: &str) -> Option<(i32, u32)> {
    let rest = id.strip_prefix("luid:")?;
    let (hi_hex, lo_hex) = rest.split_once(':')?;
    if hi_hex.len() != 8 || lo_hex.len() != 8 {
        return None;
    }
    let hi = u32::from_str_radix(hi_hex, 16).ok()? as i32;
    let lo = u32::from_str_radix(lo_hex, 16).ok()?;
    Some((hi, lo))
}

/// Parses `"vk:<ordinal>:<vendor>:<device>"` into `(ordinal, vendor_id, device_id)`.
fn parse_vk_ordinal_id(id: &str) -> Option<(usize, u32, u32)> {
    let rest = id.strip_prefix("vk:")?;
    let mut parts = rest.split(':');
    let ordinal = parts.next()?.parse::<usize>().ok()?;
    let vendor = u32::from_str_radix(parts.next()?, 16).ok()?;
    let device = u32::from_str_radix(parts.next()?, 16).ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((ordinal, vendor, device))
}

/// Multi-condition Vulkan software/CPU rasterizer filter (e.g., Mesa llvmpipe/lavapipe/softpipe
/// or Google SwiftShader).
#[must_use]
pub fn is_software_vulkan_adapter(
    device_type: wgpu::DeviceType,
    vendor_id: u32,
    device_id: u32,
    name: &str,
) -> bool {
    if device_type == wgpu::DeviceType::Cpu {
        return true;
    }
    if vendor_id == 0x10005 || (vendor_id == 0x1AE0 && device_id == 0xC0DE) {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    lower.contains("llvmpipe")
        || lower.contains("lavapipe")
        || lower.contains("swiftshader")
        || lower.contains("softpipe")
        || lower.contains("software rasterizer")
}

/// Metadata extracted from a `wgpu::Adapter` for deterministic OS <-> `wgpu` matching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdapterMatchCandidate {
    /// Exact DXGI `AdapterLuid` `(HighPart, LowPart)` queried via `adapter.as_hal::<Dx12>()`.
    pub luid: Option<(i32, u32)>,
    /// Optional PCI bus ID (`"DDDD:BB:DD.F"`) queried from Vulkan `VK_EXT_pci_bus_info`.
    pub pci_bus_id: Option<String>,
    pub vendor_id: u32,
    pub device_id: u32,
    pub name: String,
    /// True if `DeviceType::Cpu` or matched by an OS software/WARP/Vulkan rasterizer filter.
    pub is_software_or_cpu: bool,
}

/// Deterministically matches a [`GpuAdapterInfo`] against enumerated `wgpu` adapter candidates.
///
/// 1. Strictly excludes all software/WARP/`DeviceType::Cpu` candidates.
/// 2. Prefers an exact `AdapterLuid` match on Windows DXGI.
/// 3. Next matches an exact `pci:` bus ID (case-insensitive) on Linux Vulkan.
/// 4. Next matches `"vk:<ordinal>:<vendor>:<device>"` by ordinal among non-software candidates.
/// 5. Falls back to `(vendor_id, device_id, name)` and then `(vendor_id, device_id)` when
///    authoritative hardware IDs are absent.
#[must_use]
pub fn select_matching_adapter_index(
    target: &GpuAdapterInfo,
    candidates: &[AdapterMatchCandidate],
) -> Option<usize> {
    let target_luid = target.adapter_luid.or_else(|| parse_luid_id(&target.id));

    if let Some(want_luid) = target_luid
        && let Some((idx, _)) = candidates
            .iter()
            .enumerate()
            .find(|(_, c)| !c.is_software_or_cpu && c.luid == Some(want_luid))
    {
        return Some(idx);
    }

    let target_pci = target.id.strip_prefix("pci:").filter(|s| !s.is_empty());
    if let Some(want_pci) = target_pci
        && let Some((idx, _)) = candidates.iter().enumerate().find(|(_, c)| {
            !c.is_software_or_cpu
                && c.pci_bus_id
                    .as_deref()
                    .is_some_and(|p| p.eq_ignore_ascii_case(want_pci))
        })
    {
        return Some(idx);
    }

    if let Some((ord, vk_vendor, vk_device)) = parse_vk_ordinal_id(&target.id)
        && vk_vendor == target.vendor_id
        && vk_device == target.device_id
        && let Some((idx, _)) = candidates
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_software_or_cpu)
            .nth(ord)
            .filter(|(_, c)| c.vendor_id == target.vendor_id && c.device_id == target.device_id)
    {
        return Some(idx);
    }

    let want_name = target.name.trim().to_ascii_lowercase();
    if let Some((idx, _)) = candidates.iter().enumerate().find(|(_, c)| {
        !c.is_software_or_cpu
            && (target_luid.is_none() || c.luid.is_none())
            && (target_pci.is_none() || c.pci_bus_id.is_none())
            && c.vendor_id == target.vendor_id
            && c.device_id == target.device_id
            && c.name.trim().to_ascii_lowercase() == want_name
    }) {
        return Some(idx);
    }

    candidates.iter().enumerate().find_map(|(idx, c)| {
        if !c.is_software_or_cpu
            && (target_luid.is_none() || c.luid.is_none())
            && (target_pci.is_none() || c.pci_bus_id.is_none())
            && c.vendor_id == target.vendor_id
            && c.device_id == target.device_id
        {
            Some(idx)
        } else {
            None
        }
    })
}

/// Computes a safe PCIe staging-transfer size in **bytes** (multiple of 1 MiB) strictly bounded
/// by `cap = min(max_buffer_bytes, usable_local_vram_bytes / 8, 64 MiB)`.
///
/// Returns `Err` if `cap < 1 MiB` so undersized/degenerate limits are never exceeded.
pub fn compute_pcie_transfer_bytes(
    requested_bytes: u64,
    usable_local_vram_bytes: u64,
    max_buffer_bytes: u64,
) -> Result<u64, PlatformError> {
    let cap = max_buffer_bytes
        .min(if usable_local_vram_bytes > 0 {
            usable_local_vram_bytes / 8
        } else {
            64 * MIB
        })
        .min(64 * MIB);
    if cap < MIB {
        return Err(PlatformError::UnsupportedHardware(format!(
            "GPU buffer cap too small for PCIe transfer probe ({cap} B)"
        )));
    }
    let clamped = requested_bytes.max(4 * MIB).min(cap);
    let aligned = (clamped / MIB) * MIB;
    if aligned == 0 {
        return Err(PlatformError::UnsupportedHardware(
            "PCIe transfer buffer size rounded to zero".to_owned(),
        ));
    }
    Ok(aligned)
}

/// Computes a safe, cache-busting single-buffer size in **bytes** (multiple of 4096 B / `vec4<f32>`)
/// for the 3-buffer GPU STREAM Triad kernel.
///
/// Enforces:
/// - Targets `target_bytes` (default `192 MiB`, busting 64–72 MiB GPU L2/Infinity Cache).
/// - Strictly clamped `<= min(25% of local_budget, max_storage_binding_bytes, max_buffer_bytes, 256 MiB)`.
/// - On [`GpuMemoryArchitecture::UnifiedUma`] when `host_avail_phys_bytes` is known, additionally
///   keeps the 3-buffer working set `<= 25%` of free host RAM (`buf <= host_avail / 12`) to
///   prevent Windows pagefile thrashing when the laptop is under memory pressure.
/// - Enforces a `16 MiB` floor whenever hardware limits and `local_budget >= 64 MiB` permit.
pub fn compute_gpu_bandwidth_buffer_bytes(
    target_bytes: u64,
    usable_local_budget_bytes: u64,
    max_storage_binding_bytes: u64,
    max_buffer_bytes: u64,
    memory_arch: GpuMemoryArchitecture,
    host_avail_phys_bytes: Option<u64>,
) -> Result<u64, PlatformError> {
    let hw_cap = max_storage_binding_bytes
        .min(max_buffer_bytes)
        .min(GPU_BW_MAX_BUFFER_BYTES);
    if hw_cap < 4 * MIB {
        return Err(PlatformError::UnsupportedHardware(format!(
            "GPU storage buffer limit too small ({hw_cap} B)"
        )));
    }

    let budget_quarter = if usable_local_budget_bytes > 0 {
        usable_local_budget_bytes / 4
    } else {
        hw_cap
    };
    let mut upper_cap = hw_cap.min(budget_quarter);

    if memory_arch == GpuMemoryArchitecture::UnifiedUma
        && let Some(avail_phys) = host_avail_phys_bytes
        && avail_phys > 0
    {
        // Keep 3 buffers <= ~25% of immediately available host RAM to prevent swap freezes,
        // and never exceed 25% of free RAM for a single buffer when avail_phys < 192 MiB.
        let uma_safe_single = (avail_phys / 12)
            .max(GPU_BW_MIN_BUFFER_BYTES)
            .min(avail_phys / 4);
        upper_cap = upper_cap.min(uma_safe_single);
    }

    // Apply 16 MiB floor when hardware & VRAM allow >= 16 MiB, else fail cleanly if < 4 MiB.
    let desired = target_bytes.max(GPU_BW_MIN_BUFFER_BYTES);
    let clamped = if upper_cap >= GPU_BW_MIN_BUFFER_BYTES {
        desired.min(upper_cap).max(GPU_BW_MIN_BUFFER_BYTES)
    } else if upper_cap >= 4 * MIB {
        upper_cap
    } else {
        return Err(PlatformError::UnsupportedHardware(format!(
            "Usable GPU memory budget too small for bandwidth probe ({usable_local_budget_bytes} B)"
        )));
    };

    // Align down cleanly to 1 MiB (guarantees exact multiples of 4096 B & 16 B `vec4<f32>`).
    let aligned = (clamped / MIB) * MIB;
    if aligned == 0 {
        return Err(PlatformError::UnsupportedHardware(
            "GPU bandwidth buffer size rounded to zero".to_owned(),
        ));
    }
    Ok(aligned)
}

/// Computes TDR-safe outer iteration count for `compute_gemm.wgsl` from a pilot timing run,
/// strictly bounding every `queue.submit()` chunk to `< 50 ms` (`[10, 45] ms` target).
#[must_use]
pub fn compute_tdr_safe_iters(pilot_iters: u32, pilot_ms: f64, target_chunk_ms: u32) -> u32 {
    let clamped_target =
        target_chunk_ms.clamp(GPU_TDR_MIN_TARGET_CHUNK_MS, GPU_TDR_MAX_TARGET_CHUNK_MS) as f64;
    let base = pilot_iters.max(1);
    if !pilot_ms.is_finite() || pilot_ms <= 0.0 {
        return base;
    }
    let scaled = ((base as f64) * (clamped_target / pilot_ms)).round();
    if !scaled.is_finite() || scaled < 1.0 {
        1
    } else {
        (scaled as u64).clamp(1, 500_000) as u32
    }
}

/// Computes TDR-safe dispatch batch count per `queue.submit()` for the GPU bandwidth kernel.
#[must_use]
pub fn compute_bandwidth_dispatches_per_submit(pilot_ms: f64, target_chunk_ms: u32) -> u32 {
    let clamped_target =
        target_chunk_ms.clamp(GPU_TDR_MIN_TARGET_CHUNK_MS, GPU_TDR_MAX_TARGET_CHUNK_MS) as f64;
    if !pilot_ms.is_finite() || pilot_ms <= 0.0 {
        return 1;
    }
    let count = (clamped_target / pilot_ms).round();
    if !count.is_finite() || count < 1.0 {
        1
    } else {
        (count as u64).clamp(1, 32) as u32
    }
}

fn target_backend() -> wgpu::Backends {
    #[cfg(target_os = "windows")]
    {
        wgpu::Backends::DX12
    }
    #[cfg(target_os = "linux")]
    {
        wgpu::Backends::VULKAN
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        wgpu::Backends::PRIMARY
    }
}

/// Runs the complete `wgpu` GPU micro-benchmark suite for `target` with full panic
/// containment (`catch_unwind`) so broken drivers / headless systems degrade cleanly to CPU-only.
pub fn benchmark_gpu_wgpu(
    target: &GpuAdapterInfo,
    config: &GpuBenchConfig,
    host_avail_phys_bytes: Option<u64>,
) -> Result<GpuBenchmarkResult, PlatformError> {
    match catch_unwind(AssertUnwindSafe(|| {
        benchmark_gpu_wgpu_inner(target, config, host_avail_phys_bytes)
    })) {
        Ok(res) => res,
        Err(payload) => {
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_owned()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown panic inside wgpu backend".to_owned()
            };
            Err(PlatformError::BenchmarkFailed(format!(
                "GPU benchmark panicked safely and degraded to CPU-only: {msg}"
            )))
        }
    }
}

/// Windows DX12 forwarding wrapper preserving the existing public entry point.
#[cfg(target_os = "windows")]
pub fn benchmark_gpu_dx12(
    target: &GpuAdapterInfo,
    config: &GpuBenchConfig,
    host_avail_phys_bytes: Option<u64>,
) -> Result<GpuBenchmarkResult, PlatformError> {
    benchmark_gpu_wgpu(target, config, host_avail_phys_bytes)
}

fn inspect_wgpu_adapter(adapter: &wgpu::Adapter) -> AdapterMatchCandidate {
    let info = adapter.get_info();
    let mut is_sw = info.device_type == wgpu::DeviceType::Cpu;

    #[cfg(target_os = "windows")]
    {
        if crate::platform::windows::dxgi::is_software_or_warp_adapter(
            0,
            info.vendor,
            info.device,
            &info.name,
        ) {
            is_sw = true;
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        if is_software_vulkan_adapter(info.device_type, info.vendor, info.device, &info.name) {
            is_sw = true;
        }
    }

    #[cfg(target_os = "windows")]
    let luid = {
        let mut found_luid = None;
        // SAFETY: `as_hal::<Dx12>()` holds an internal read lock on the DX12 HAL adapter;
        // `GetDesc1()` is a read-only COM query returning `DXGI_ADAPTER_DESC1` by value.
        if let Some(hal_adapter) = unsafe { adapter.as_hal::<wgpu::hal::api::Dx12>() }
            && let Ok(desc1) = unsafe { hal_adapter.raw_adapter().GetDesc1() }
        {
            found_luid = Some((desc1.AdapterLuid.HighPart, desc1.AdapterLuid.LowPart));
            let dxgi_name = crate::platform::windows::dxgi::decode_utf16_nul(&desc1.Description);
            if crate::platform::windows::dxgi::is_software_or_warp_adapter(
                desc1.Flags,
                desc1.VendorId,
                desc1.DeviceId,
                &dxgi_name,
            ) {
                is_sw = true;
            }
        }
        found_luid
    };
    #[cfg(not(target_os = "windows"))]
    let luid = None;

    let pci_bus_id = (!info.device_pci_bus_id.is_empty()).then_some(info.device_pci_bus_id);

    AdapterMatchCandidate {
        luid,
        pci_bus_id,
        vendor_id: info.vendor,
        device_id: info.device,
        name: info.name,
        is_software_or_cpu: is_sw,
    }
}

fn benchmark_gpu_wgpu_inner(
    target: &GpuAdapterInfo,
    config: &GpuBenchConfig,
    host_avail_phys_bytes: Option<u64>,
) -> Result<GpuBenchmarkResult, PlatformError> {
    let backend = target_backend();
    let mut inst_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    inst_desc.backends = backend;
    inst_desc.flags = wgpu::InstanceFlags::empty();
    // On Windows, explicitly enforce inbox FXC (`d3dcompiler_47.dll`) so stale `dxcompiler.dll`
    // files on a user's PATH can never break `Auto` fallback (`docs/research_windows_hw.md` §2.2).
    #[cfg(target_os = "windows")]
    {
        inst_desc.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
    }
    let instance = wgpu::Instance::new(inst_desc);

    let adapters = pollster::block_on(instance.enumerate_adapters(backend));
    if adapters.is_empty() {
        return Err(PlatformError::UnsupportedHardware(
            "No hardware wgpu adapters available".to_owned(),
        ));
    }

    let candidates: Vec<AdapterMatchCandidate> =
        adapters.iter().map(inspect_wgpu_adapter).collect();
    let matched_idx = select_matching_adapter_index(target, &candidates).ok_or_else(|| {
        PlatformError::UnsupportedHardware(format!(
            "No hardware wgpu adapter matched '{}' ({})",
            target.name, target.id
        ))
    })?;
    let adapter = &adapters[matched_idx];
    let limits = adapter.limits();

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("which-model-ai-wgpu-bench"),
        required_features: wgpu::Features::empty(),
        required_limits: limits.clone(),
        ..Default::default()
    }))
    .map_err(|e| PlatformError::BenchmarkFailed(format!("wgpu request_device failed: {e}")))?;

    // Capture any uncaptured validation/OOM/internal errors cleanly instead of aborting.
    let captured_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let err_slot = Arc::clone(&captured_error);
    device.on_uncaptured_error(Arc::new(move |err| {
        if let Ok(mut guard) = err_slot.lock()
            && guard.is_none()
        {
            *guard = Some(err.to_string());
        }
    }));

    // 1. Bandwidth benchmark FIRST (low thermal footprint before sustained compute).
    let buf_bytes = compute_gpu_bandwidth_buffer_bytes(
        config.target_buffer_bytes,
        target.usable_local_vram_bytes(),
        limits.max_storage_buffer_binding_size,
        limits.max_buffer_size,
        target.memory_arch,
        host_avail_phys_bytes,
    )?;
    let vram_bandwidth_gb_s = run_bandwidth_bench(&device, &queue, buf_bytes, &limits, config)?;
    check_uncaptured_error(&captured_error)?;

    // 2. PCIe H2D/D2H transfer benchmark on Discrete GPUs ONLY (skipped on UnifiedUma).
    let (pcie_h2d_gb_s, pcie_d2h_gb_s) = match target.memory_arch {
        GpuMemoryArchitecture::Discrete => {
            let (h2d, d2h) = run_pcie_transfer_bench(
                &device,
                &queue,
                target.usable_local_vram_bytes(),
                limits.max_buffer_size,
                config,
            )?;
            check_uncaptured_error(&captured_error)?;
            (h2d, d2h)
        }
        GpuMemoryArchitecture::UnifiedUma => (None, None),
    };

    // 3. TDR-safe register-tiled FP32 FMA compute benchmark (warmup -> burst -> sustained tau).
    let (fp32_burst_gflops, thermal_tau) = run_compute_bench(&device, &queue, &limits, config)?;
    check_uncaptured_error(&captured_error)?;

    Ok(GpuBenchmarkResult {
        adapter_id: target.id.clone(),
        vram_bandwidth_gb_s,
        fp32_gflops: fp32_burst_gflops,
        pcie_h2d_gb_s,
        pcie_d2h_gb_s,
        buffer_size_bytes: buf_bytes,
        thermal_stability_ratio: Some(thermal_tau),
    })
}

fn check_uncaptured_error(slot: &Arc<Mutex<Option<String>>>) -> Result<(), PlatformError> {
    if let Ok(guard) = slot.lock()
        && let Some(msg) = guard.as_ref()
    {
        return Err(PlatformError::BenchmarkFailed(format!(
            "wgpu runtime error: {msg}"
        )));
    }
    Ok(())
}

fn submit_and_wait(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    cmd: wgpu::CommandBuffer,
) -> Result<f64, PlatformError> {
    let t0 = Instant::now();
    let sub_idx = queue.submit(std::iter::once(cmd));
    device
        .poll(wgpu::PollType::Wait {
            submission_index: sub_idx,
            timeout: Some(GPU_POLL_TIMEOUT),
        })
        .map_err(|e| {
            PlatformError::BenchmarkFailed(format!("GPU submission poll/TDR failure: {e}"))
        })?;
    Ok(t0.elapsed().as_secs_f64())
}

fn readback_bytes(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    src: &wgpu::Buffer,
    len: u64,
) -> Result<Vec<u8>, PlatformError> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("verify-readback"),
        size: len,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("verify-readback-enc"),
    });
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, len);
    let _ = submit_and_wait(device, queue, enc.finish())?;

    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(GPU_POLL_TIMEOUT),
        })
        .map_err(|e| PlatformError::BenchmarkFailed(format!("readback poll failed: {e}")))?;

    rx.recv_timeout(GPU_POLL_TIMEOUT)
        .map_err(|e| {
            PlatformError::BenchmarkFailed(format!("readback channel timeout/error: {e}"))
        })?
        .map_err(|e| PlatformError::BenchmarkFailed(format!("readback map_async error: {e}")))?;

    let data = slice
        .get_mapped_range()
        .map_err(|e| {
            PlatformError::BenchmarkFailed(format!("readback get_mapped_range error: {e}"))
        })?
        .to_vec();
    staging.unmap();
    Ok(data)
}

fn run_bandwidth_bench(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buf_bytes: u64,
    limits: &wgpu::Limits,
    config: &GpuBenchConfig,
) -> Result<f64, PlatformError> {
    let num_vec4 = u32::try_from(buf_bytes / 16).map_err(|_| {
        PlatformError::BenchmarkFailed(
            "GPU bandwidth buffer exceeds u32 vec4 index range".to_owned(),
        )
    })?;
    // Grid-stride dispatch with 4 vec4 elements per thread -> strictly <= 65,535 (and adapter max) workgroups!
    let max_wg = MAX_WORKGROUPS_1D
        .min(limits.max_compute_workgroups_per_dimension)
        .max(1);
    let workgroups = num_vec4.div_ceil(WORKGROUP_SIZE * 4).clamp(1, max_wg);
    let stride = workgroups.saturating_mul(WORKGROUP_SIZE);

    let storage_usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
    let buf_a = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stream-a"),
        size: buf_bytes,
        usage: storage_usage,
        mapped_at_creation: false,
    });
    let buf_b = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stream-b"),
        size: buf_bytes,
        usage: storage_usage,
        mapped_at_creation: false,
    });
    let buf_c = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stream-c"),
        size: buf_bytes,
        usage: storage_usage,
        mapped_at_creation: false,
    });
    let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("stream-params"),
        size: std::mem::size_of::<TriadParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bandwidth-wgsl"),
        source: wgpu::ShaderSource::Wgsl(BANDWIDTH_WGSL.into()),
    });

    // Init pipeline (`dst_a` + `params` only)
    let init_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("init-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let init_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("init-pl"),
        bind_group_layouts: &[Some(&init_bgl)],
        immediate_size: 0,
    });
    let init_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("init-fill-pipeline"),
        layout: Some(&init_pl),
        module: &shader,
        entry_point: Some("init_fill"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    // Initialize `a = 1.0`, `b = 2.0`, `c = 0.5` on GPU.
    for (target_buf, fill_val) in [(&buf_a, 1.0_f32), (&buf_b, 2.0_f32), (&buf_c, 0.5_f32)] {
        let p = TriadParams {
            num_vec4,
            stride,
            scalar: fill_val,
            _pad: 0,
        };
        queue.write_buffer(&params_buf, 0, bytemuck::bytes_of(&p));
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("init-bg"),
            layout: &init_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: target_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("init-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("init-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&init_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(workgroups, 1, 1);
        }
        let _ = submit_and_wait(device, queue, enc.finish())?;
    }

    // STREAM Triad pipeline (`src_b`, `src_c`, `dst_a`, `params`)
    let triad_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("triad-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let triad_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("triad-pl"),
        bind_group_layouts: &[Some(&triad_bgl)],
        immediate_size: 0,
    });
    let triad_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("stream-triad-pipeline"),
        layout: Some(&triad_pl),
        module: &shader,
        entry_point: Some("stream_triad"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    let triad_params = TriadParams {
        num_vec4,
        stride,
        scalar: 3.0_f32,
        _pad: 0,
    };
    queue.write_buffer(&params_buf, 0, bytemuck::bytes_of(&triad_params));
    let triad_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("triad-bg"),
        layout: &triad_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf_b.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: buf_c.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: buf_a.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: params_buf.as_entire_binding(),
            },
        ],
    });

    let run_triad_batch = |dispatches: u32| -> Result<f64, PlatformError> {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("triad-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("triad-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&triad_pipeline);
            pass.set_bind_group(0, &triad_bg, &[]);
            for _ in 0..dispatches {
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
        }
        submit_and_wait(device, queue, enc.finish())
    };

    // Adaptive pilot (1 dispatch) so fast dGPUs batch up to ~35 ms/submit while slow iGPUs stay < 50 ms.
    let pilot_secs = run_triad_batch(1)?;
    let dispatches_per_submit =
        compute_bandwidth_dispatches_per_submit(pilot_secs * 1_000.0, config.target_chunk_ms);

    // Warmup passes to settle clocks (`P8 -> P0`) and residency.
    let warmups = config.warmup_passes.max(1);
    for _ in 0..warmups {
        let _ = run_triad_batch(dispatches_per_submit)?;
    }

    // Timed passes: separate command submissions, taking median GB/s for stability.
    let timed_passes = config.timed_passes.max(3);
    let bytes_per_submit = (3.0 * (buf_bytes as f64)) * (dispatches_per_submit as f64);
    let mut samples_gb_s = Vec::with_capacity(timed_passes as usize);
    for _ in 0..timed_passes {
        let dt = run_triad_batch(dispatches_per_submit)?;
        if dt > 0.0 && dt.is_finite() {
            samples_gb_s.push(bytes_per_submit / (dt * DECIMAL_GIGA));
        }
    }

    // Verify exact STREAM Triad arithmetic on GPU (`2.0 + 3.0 * 0.5 == 3.5`) to rule out DCE.
    let raw = readback_bytes(device, queue, &buf_a, 16)?;
    let vals: &[f32] = bytemuck::cast_slice(&raw);
    for &v in vals {
        if (v - 3.5_f32).abs() > 1e-4 {
            return Err(PlatformError::BenchmarkFailed(format!(
                "GPU STREAM Triad verification failed: expected 3.5, got {v}"
            )));
        }
    }

    if samples_gb_s.is_empty() {
        return Err(PlatformError::BenchmarkFailed(
            "GPU bandwidth probe collected zero valid samples".to_owned(),
        ));
    }

    Ok(median(&samples_gb_s))
}

fn run_compute_bench(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    limits: &wgpu::Limits,
    config: &GpuBenchConfig,
) -> Result<(f64, f64), PlatformError> {
    let actual_workgroups = COMPUTE_WORKGROUPS
        .min(limits.max_compute_workgroups_per_dimension)
        .max(1);
    let actual_threads = (actual_workgroups as u64) * (WORKGROUP_SIZE as u64);

    // Deterministic 256-entry packed Q4 (`8` nibbles per `u32`, values `0..=15`) seed buffer.
    let mut q4_host = [0u32; 256];
    for (i, slot) in q4_host.iter_mut().enumerate() {
        let mut word = 0u32;
        for nib_idx in 0..8u32 {
            let nib = ((i as u32 * 7 + nib_idx * 3 + 5) & 0xF) << (nib_idx * 4);
            word |= nib;
        }
        *slot = word;
    }

    let q4_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compute-q4-weights"),
        size: std::mem::size_of_val(&q4_host) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&q4_buf, 0, bytemuck::cast_slice(&q4_host));

    let out_bytes = actual_threads * 16; // 262,144 * 16 B = 4.0 MiB at default COMPUTE_WORKGROUPS
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compute-out"),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("compute-params"),
        size: std::mem::size_of::<ComputeParams>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("compute-gemm-wgsl"),
        source: wgpu::ShaderSource::Wgsl(COMPUTE_GEMM_WGSL.into()),
    });

    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("compute-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("compute-pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("fp32-fma-q4-pipeline"),
        layout: Some(&pl),
        module: &shader,
        entry_point: Some("fp32_fma_q4_tiled"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("compute-bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: q4_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: params_buf.as_entire_binding(),
            },
        ],
    });

    let run_chunk = |iters: u32| -> Result<f64, PlatformError> {
        let p = ComputeParams {
            iters,
            q4_mask: 255,
            _pad0: 0,
            _pad1: 0,
        };
        queue.write_buffer(&params_buf, 0, bytemuck::bytes_of(&p));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("compute-enc"),
        });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("compute-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(actual_workgroups, 1, 1);
        }
        submit_and_wait(device, queue, enc.finish())
    };

    // Adaptive TDR-safe pilot calibration: start tiny (`8` iters = 0.54 GFLOPs -> < 1 ms on Vega 6)
    // and scale cleanly so every chunk targets `<= 45 ms` (strictly < 50 ms << 2000 ms WDDM TDR).
    let mut pilot_iters: u32 = 8;
    let mut chunk_iters: u32 = pilot_iters;
    for _ in 0..6 {
        let dt_ms = run_chunk(pilot_iters)? * 1_000.0;
        if dt_ms >= 8.0 {
            chunk_iters = compute_tdr_safe_iters(pilot_iters, dt_ms, config.target_chunk_ms);
            break;
        }
        pilot_iters = pilot_iters.saturating_mul(4).min(65_536);
        chunk_iters = pilot_iters;
    }

    // Warmup chunks to ramp GPU clocks (`P8 -> P0`).
    let warmups = config.warmup_passes.max(2);
    for _ in 0..warmups {
        let dt_ms = run_chunk(chunk_iters)? * 1_000.0;
        if dt_ms > 120.0 && chunk_iters > 1 {
            chunk_iters = (chunk_iters / 2).max(1);
        }
    }

    // Burst + sustained compute window with separate command submissions per chunk.
    let min_samples = config.timed_passes.max(6) as usize;
    let sustained_window = Duration::from_millis(u64::from(config.sustained_ms));
    let start_window = Instant::now();
    let mut samples_gflops = Vec::with_capacity(min_samples.max(16));

    const MAX_ZERO_DT_RETRIES: u32 = 8;
    let mut zero_dt_retries = 0u32;

    loop {
        let dt = run_chunk(chunk_iters)?;
        if dt > 0.0 && dt.is_finite() {
            zero_dt_retries = 0;
            let flops = (actual_threads as f64)
                * (chunk_iters as f64)
                * (COMPUTE_FLOPS_PER_THREAD_ITER as f64);
            samples_gflops.push(flops / (dt * DECIMAL_GIGA));
        } else {
            zero_dt_retries += 1;
            if zero_dt_retries >= MAX_ZERO_DT_RETRIES {
                return Err(PlatformError::BenchmarkFailed(
                    "GPU compute timer returned non-positive/non-finite elapsed time repeatedly"
                        .to_owned(),
                ));
            }
        }
        // Dynamic TDR safeguard: halve chunk size if severe throttling pushes a chunk past 150 ms.
        if dt * 1_000.0 > 150.0 && chunk_iters > 1 {
            chunk_iters = (chunk_iters / 2).max(1);
        }
        if samples_gflops.len() >= min_samples && start_window.elapsed() >= sustained_window {
            break;
        }
    }

    // Readback check: every output lane must be finite and near the convergent fixed point `4.0`.
    let raw = readback_bytes(device, queue, &out_buf, 64)?;
    let vals: &[f32] = bytemuck::cast_slice(&raw);
    for &v in vals {
        if !v.is_finite() || !(2.0..=6.0).contains(&v) {
            return Err(PlatformError::BenchmarkFailed(format!(
                "GPU compute verification failed: unexpected reduced value {v}"
            )));
        }
    }

    let burst_gflops = samples_gflops.iter().copied().fold(0.0_f64, f64::max);
    let half_start = samples_gflops.len() / 2;
    let sustained_gflops = median(&samples_gflops[half_start..]);
    let thermal_tau = compute_thermal_tau(burst_gflops, sustained_gflops);

    Ok((burst_gflops, thermal_tau))
}

fn run_pcie_transfer_bench(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    usable_local_vram_bytes: u64,
    max_buffer_bytes: u64,
    config: &GpuBenchConfig,
) -> Result<(Option<f64>, Option<f64>), PlatformError> {
    let transfer_bytes = compute_pcie_transfer_bytes(
        config.pcie_transfer_bytes,
        usable_local_vram_bytes,
        max_buffer_bytes,
    )?;

    let upload_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pcie-upload"),
        size: transfer_bytes,
        usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: true,
    });
    {
        let mut view = upload_buf.slice(..).get_mapped_range_mut().map_err(|e| {
            PlatformError::BenchmarkFailed(format!("PCIe upload get_mapped_range_mut error: {e}"))
        })?;
        // Write deterministic 1 MiB chunks into write-combined upload memory via `WriteOnly::copy_from_slice`.
        let chunk_bytes = (MIB as usize).min(view.len());
        let mut pattern_chunk = vec![0u8; chunk_bytes];
        for (idx, dst) in pattern_chunk.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let word = (idx as u32).wrapping_mul(2654435761).to_le_bytes();
            *dst = word;
        }
        let mut off = 0usize;
        while off < view.len() {
            let step = chunk_bytes.min(view.len() - off);
            view.slice(off..off + step)
                .copy_from_slice(&pattern_chunk[..step]);
            off += step;
        }
    }
    upload_buf.unmap();

    let device_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pcie-device"),
        size: transfer_bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pcie-readback"),
        size: transfer_bytes,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let copy_once = |src: &wgpu::Buffer, dst: &wgpu::Buffer| -> Result<f64, PlatformError> {
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("pcie-copy-enc"),
        });
        enc.copy_buffer_to_buffer(src, 0, dst, 0, transfer_bytes);
        submit_and_wait(device, queue, enc.finish())
    };

    // H2D: 1 warmup + 5 timed transfers
    let _ = copy_once(&upload_buf, &device_buf)?;
    let mut h2d_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let dt = copy_once(&upload_buf, &device_buf)?;
        if dt > 0.0 && dt.is_finite() {
            h2d_samples.push((transfer_bytes as f64) / (dt * DECIMAL_GIGA));
        }
    }

    // D2H: 1 warmup + 5 timed transfers
    let _ = copy_once(&device_buf, &readback_buf)?;
    let mut d2h_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let dt = copy_once(&device_buf, &readback_buf)?;
        if dt > 0.0 && dt.is_finite() {
            d2h_samples.push((transfer_bytes as f64) / (dt * DECIMAL_GIGA));
        }
    }

    // Verify first 16 bytes survived H2D -> D2H intact.
    let slice = readback_buf.slice(0..16);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(GPU_POLL_TIMEOUT),
        })
        .map_err(|e| PlatformError::BenchmarkFailed(format!("PCIe verify poll failed: {e}")))?;
    rx.recv_timeout(GPU_POLL_TIMEOUT)
        .map_err(|e| {
            PlatformError::BenchmarkFailed(format!("PCIe verify channel timeout/error: {e}"))
        })?
        .map_err(|e| PlatformError::BenchmarkFailed(format!("PCIe verify map error: {e}")))?;
    {
        let view = slice.get_mapped_range().map_err(|e| {
            PlatformError::BenchmarkFailed(format!("PCIe verify get_mapped_range error: {e}"))
        })?;
        let words: &[u32] = bytemuck::cast_slice(&view);
        for (idx, &w) in words.iter().enumerate() {
            let expected = (idx as u32).wrapping_mul(2654435761);
            if w != expected {
                return Err(PlatformError::BenchmarkFailed(format!(
                    "PCIe transfer verify mismatch at word {idx}: got {w:#x}, expected {expected:#x}"
                )));
            }
        }
    }
    readback_buf.unmap();

    let h2d = (!h2d_samples.is_empty()).then(|| median(&h2d_samples));
    let d2h = (!d2h_samples.is_empty()).then(|| median(&d2h_samples));
    Ok((h2d, d2h))
}
