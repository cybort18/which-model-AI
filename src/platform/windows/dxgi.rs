//! Native Windows DXGI 1.4/1.6 hardware GPU adapter discovery, WARP/software rejection,
//! `IDXGIAdapter3::QueryVideoMemoryInfo` (`LOCAL` / `NON_LOCAL` live WDDM budgets), and
//! `D3D12_FEATURE_DATA_ARCHITECTURE` (`UMA`) classification.
//!
//! All Win32/DXGI/D3D12 COM signatures are verified against `windows = "0.62.2"` and
//! `docs/research_windows_hw.md` §2.4, §3.1, §3.2, and §3.4.

use crate::platform::{
    GpuAdapterInfo, GpuComputeClass, GpuMemoryArchitecture, GpuVendor, PlatformError,
};
use std::collections::HashSet;
use std::mem::size_of;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_ARCHITECTURE, D3D12_FEATURE_DATA_ARCHITECTURE, D3D12CreateDevice, ID3D12Device,
};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, CreateDXGIFactory2, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
    DXGI_ERROR_NOT_FOUND, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO, IDXGIAdapter1,
    IDXGIAdapter3, IDXGIFactory1, IDXGIFactory6,
};
use windows::core::Interface;

/// Microsoft PCI vendor ID used by WARP / Microsoft Basic Render Driver (`0x1414`).
pub const MICROSOFT_VENDOR_ID: u32 = 0x1414;
/// Microsoft Basic Render Driver (WARP) PCI device ID (`0x008C`).
pub const MICROSOFT_WARP_DEVICE_ID: u32 = 0x008C;

/// Formats a Windows `LUID` `(HighPart, LowPart)` into a stable canonical adapter ID string.
#[must_use]
pub fn format_luid_id(luid: (i32, u32)) -> String {
    format!("luid:{:08x}:{:08x}", luid.0 as u32, luid.1)
}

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

/// Decodes a NUL-terminated UTF-16 `DXGI_ADAPTER_DESC1::Description` array into a trimmed `String`.
#[must_use]
pub fn decode_utf16_nul(buf: &[u16]) -> String {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..len]).trim().to_owned()
}

/// Multi-condition software / WARP rasterizer filter (`docs/research_windows_hw.md` §3.4).
///
/// Headless Windows VMs/CI runners can expose a second WARP adapter with
/// `DXGI_ADAPTER_FLAG_SOFTWARE` intentionally cleared, so we reject ANY adapter matching:
/// 1. `(flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0`, OR
/// 2. `vendor_id == 0x1414` (Microsoft) AND (`device_id == 0x008C` OR name mentions
///    `"Microsoft Basic Render Driver"` or `"WARP"`).
#[must_use]
pub fn is_software_or_warp_adapter(flags: u32, vendor_id: u32, device_id: u32, name: &str) -> bool {
    if (flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0 {
        return true;
    }
    if vendor_id == MICROSOFT_VENDOR_ID {
        if device_id == MICROSOFT_WARP_DEVICE_ID {
            return true;
        }
        let lower = name.to_ascii_lowercase();
        if lower.contains("microsoft basic render driver") || lower.contains("warp") {
            return true;
        }
    }
    false
}

/// Classifies an adapter as [`GpuMemoryArchitecture::UnifiedUma`] vs [`GpuMemoryArchitecture::Discrete`].
///
/// Prefers the authoritative `D3D12_FEATURE_DATA_ARCHITECTURE::UMA` query whenever available;
/// falls back cleanly to DXGI segment heuristics only when D3D12 device creation is unsupported.
#[must_use]
pub fn classify_memory_architecture(
    d3d12_uma: Option<bool>,
    dedicated_vram_bytes: u64,
    non_local_budget_bytes: u64,
    shared_system_memory_bytes: u64,
) -> GpuMemoryArchitecture {
    if let Some(is_uma) = d3d12_uma {
        return if is_uma {
            GpuMemoryArchitecture::UnifiedUma
        } else {
            GpuMemoryArchitecture::Discrete
        };
    }

    // Fallback heuristic if D3D12CheckFeatureSupport is unavailable (e.g., pre-D3D12 driver):
    // Per Microsoft Learn & AMD D3D12MA, UMA adapters report `NON_LOCAL.Budget == 0` with small
    // BIOS carve-out (`<= 2 GiB`) and shared system memory exceeding dedicated carve-out.
    const TWO_GIB: u64 = 2 * 1024 * 1024 * 1024;
    if non_local_budget_bytes == 0
        && dedicated_vram_bytes <= TWO_GIB
        && shared_system_memory_bytes > dedicated_vram_bytes
    {
        GpuMemoryArchitecture::UnifiedUma
    } else {
        GpuMemoryArchitecture::Discrete
    }
}

/// Queries `D3D12_FEATURE_DATA_ARCHITECTURE::UMA` directly from D3D12 for `adapter`.
///
/// Returns `Some(uma)` when D3D12 device creation succeeds, or `None` if the adapter
/// does not support D3D12 feature level 11.0 (e.g., very old DX11-only hardware).
fn query_d3d12_uma(adapter: &IDXGIAdapter1) -> Option<bool> {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: `adapter` is a valid `IDXGIAdapter1` COM pointer (which implements `IUnknown`),
    // and `device` receives an owning `ID3D12Device` released automatically on `Drop`.
    let create_res = unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) };
    if create_res.is_err() {
        return None;
    }
    let dev = device?;

    let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE {
        NodeIndex: 0,
        ..Default::default()
    };
    // SAFETY: `arch` is a valid, properly sized `D3D12_FEATURE_DATA_ARCHITECTURE` matching
    // `D3D12_FEATURE_ARCHITECTURE`.
    let check_res = unsafe {
        dev.CheckFeatureSupport(
            D3D12_FEATURE_ARCHITECTURE,
            (&mut arch as *mut D3D12_FEATURE_DATA_ARCHITECTURE).cast(),
            size_of::<D3D12_FEATURE_DATA_ARCHITECTURE>() as u32,
        )
    };
    if check_res.is_ok() {
        Some(arch.UMA.as_bool())
    } else {
        None
    }
}

/// Enumerates raw DXGI adapters preferring `IDXGIFactory6::EnumAdapterByGpuPreference(HIGH_PERFORMANCE)`,
/// falling back cleanly to `IDXGIFactory1::EnumAdapters1` on pre-1803 Windows 10 systems.
fn enumerate_dxgi_adapters_raw() -> Result<(Vec<IDXGIAdapter1>, bool), PlatformError> {
    // SAFETY: `CreateDXGIFactory2` with flags=0 is a standard thread-safe COM factory creation.
    if let Ok(factory6) =
        unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) }
    {
        let mut adapters = Vec::new();
        let mut idx = 0u32;
        loop {
            // SAFETY: `EnumAdapterByGpuPreference` returns an owning `IDXGIAdapter1` or
            // `DXGI_ERROR_NOT_FOUND` once enumeration completes.
            match unsafe {
                factory6.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                    idx,
                    DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                )
            } {
                Ok(adapter) => {
                    adapters.push(adapter);
                    idx = idx.saturating_add(1);
                }
                Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(e) => {
                    return Err(PlatformError::ProbeFailed(format!(
                        "IDXGIFactory6::EnumAdapterByGpuPreference failed at index {idx}: {e}"
                    )));
                }
            }
        }
        return Ok((adapters, true));
    }

    // Fallback to DXGI 1.1 (`IDXGIFactory1::EnumAdapters1`).
    // SAFETY: `CreateDXGIFactory1` creates a standard COM factory released automatically on `Drop`.
    let factory1 = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }
        .map_err(|e| PlatformError::ProbeFailed(format!("CreateDXGIFactory1 failed: {e}")))?;

    let mut adapters = Vec::new();
    let mut idx = 0u32;
    loop {
        // SAFETY: `EnumAdapters1` returns an owning `IDXGIAdapter1` or `DXGI_ERROR_NOT_FOUND`.
        match unsafe { factory1.EnumAdapters1(idx) } {
            Ok(adapter) => {
                adapters.push(adapter);
                idx = idx.saturating_add(1);
            }
            Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
            Err(e) => {
                return Err(PlatformError::ProbeFailed(format!(
                    "IDXGIFactory1::EnumAdapters1 failed at index {idx}: {e}"
                )));
            }
        }
    }
    Ok((adapters, false))
}

/// Enumerates all hardware GPUs on Windows via DXGI 1.4/1.6 + D3D12 UMA detection,
/// strictly filtering out WARP / Microsoft Basic Render Driver software adapters.
pub fn probe_gpu_adapters() -> Result<Vec<GpuAdapterInfo>, PlatformError> {
    let (raw_adapters, ordered_by_high_perf) = enumerate_dxgi_adapters_raw()?;

    let mut seen_luids: HashSet<(i32, u32)> = HashSet::new();
    let mut results = Vec::new();

    for adapter1 in raw_adapters {
        // SAFETY: `GetDesc1` is a read-only COM query returning `DXGI_ADAPTER_DESC1` by value.
        let desc = match unsafe { adapter1.GetDesc1() } {
            Ok(d) => d,
            Err(_) => continue,
        };

        let name = decode_utf16_nul(&desc.Description);
        if is_software_or_warp_adapter(desc.Flags, desc.VendorId, desc.DeviceId, &name) {
            continue;
        }

        let luid = (desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart);
        if !seen_luids.insert(luid) {
            continue;
        }

        // Query live WDDM local & non-local budgets via `IDXGIAdapter3::QueryVideoMemoryInfo`.
        let (local_budget_bytes, local_current_usage_bytes, raw_non_local_budget_bytes) =
            if let Ok(adapter3) = adapter1.cast::<IDXGIAdapter3>() {
                let mut local_info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                let mut non_local_info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                // SAFETY: Both `local_info` and `non_local_info` are valid mutable out-pointers.
                let local_ok = unsafe {
                    adapter3.QueryVideoMemoryInfo(
                        0,
                        DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                        &mut local_info,
                    )
                }
                .is_ok();
                let non_local_ok = unsafe {
                    adapter3.QueryVideoMemoryInfo(
                        0,
                        DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
                        &mut non_local_info,
                    )
                }
                .is_ok();

                let (lb, lu) = if local_ok {
                    (local_info.Budget, local_info.CurrentUsage)
                } else {
                    (0, 0)
                };
                let nlb = if non_local_ok {
                    non_local_info.Budget
                } else {
                    0
                };
                (lb, lu, nlb)
            } else {
                (0, 0, 0)
            };

        let dedicated_vram_bytes = desc.DedicatedVideoMemory as u64;
        let shared_system_memory_bytes = desc.SharedSystemMemory as u64;

        let d3d12_uma = query_d3d12_uma(&adapter1);
        let memory_arch = classify_memory_architecture(
            d3d12_uma,
            dedicated_vram_bytes,
            raw_non_local_budget_bytes,
            shared_system_memory_bytes,
        );

        // Per Microsoft Learn & AMD D3D12MA, `NON_LOCAL` is always 0 on UMA.
        let non_local_budget_bytes = match memory_arch {
            GpuMemoryArchitecture::UnifiedUma => 0,
            GpuMemoryArchitecture::Discrete => raw_non_local_budget_bytes,
        };

        let vendor = GpuVendor::from_pci_vendor_id(desc.VendorId);
        let compute_class = GpuComputeClass::infer(vendor, memory_arch, &name);
        let is_high_performance_preferred = ordered_by_high_perf && results.is_empty();

        results.push(GpuAdapterInfo {
            id: format_luid_id(luid),
            adapter_luid: Some(luid),
            name,
            vendor,
            vendor_id: desc.VendorId,
            device_id: desc.DeviceId,
            memory_arch,
            compute_class,
            dedicated_vram_bytes,
            shared_system_memory_bytes,
            local_budget_bytes,
            local_current_usage_bytes,
            non_local_budget_bytes,
            is_high_performance_preferred,
        });
    }

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn warp_and_software_adapters_are_strictly_rejected() {
        let sw_flag = DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32;

        // Standard WARP with software flag set
        assert!(is_software_or_warp_adapter(
            sw_flag,
            0x1414,
            0x008C,
            "Microsoft Basic Render Driver"
        ));
        // Headless/VM second WARP adapter with software flag CLEARED (wgpu-hal pitfall!)
        assert!(is_software_or_warp_adapter(
            0,
            0x1414,
            0x008C,
            "Microsoft Basic Render Driver"
        ));
        assert!(is_software_or_warp_adapter(
            0,
            0x1414,
            0x9999,
            "Microsoft Basic Render Driver"
        ));
        assert!(is_software_or_warp_adapter(0, 0x1414, 0x1234, "DX12 WARP"));
        // Non-Microsoft adapter with software flag set
        assert!(is_software_or_warp_adapter(
            sw_flag,
            0x1002,
            0x164C,
            "Software Rasterizer"
        ));

        // Real hardware GPUs MUST NOT be rejected
        assert!(!is_software_or_warp_adapter(
            0,
            0x1002,
            0x164C,
            "AMD Radeon(TM) Graphics"
        ));
        assert!(!is_software_or_warp_adapter(
            0,
            0x10DE,
            0x2684,
            "NVIDIA GeForce RTX 4090"
        ));
        assert!(!is_software_or_warp_adapter(
            0,
            0x8086,
            0x64A0,
            "Intel(R) Arc(TM) 140V GPU"
        ));
    }

    #[test]
    fn memory_architecture_classification_handles_d3d12_uma_and_fallback() {
        // Authoritative D3D12 UMA = true (e.g., Ryzen 3 5300U Vega 6: 495 MiB dedicated, 5798 MiB shared)
        assert_eq!(
            classify_memory_architecture(Some(true), 495 * MIB, 0, 5_798 * MIB),
            GpuMemoryArchitecture::UnifiedUma
        );
        // Authoritative D3D12 UMA = false (e.g., RTX 4060 8GB: 8 GiB dedicated, 8 GiB non-local)
        assert_eq!(
            classify_memory_architecture(Some(false), 8 * GIB, 8 * GIB, 8 * GIB),
            GpuMemoryArchitecture::Discrete
        );
        // Even an APU with large 4 GiB BIOS UMA carve-out is UMA when D3D12 reports UMA=true
        assert_eq!(
            classify_memory_architecture(Some(true), 4 * GIB, 0, 14 * GIB),
            GpuMemoryArchitecture::UnifiedUma
        );
        // Fallback when D3D12CreateDevice unavailable
        assert_eq!(
            classify_memory_architecture(None, 512 * MIB, 0, 6 * GIB),
            GpuMemoryArchitecture::UnifiedUma
        );
        assert_eq!(
            classify_memory_architecture(None, 8 * GIB, 8 * GIB, 8 * GIB),
            GpuMemoryArchitecture::Discrete
        );
    }

    #[test]
    fn luid_formatting_and_parsing_round_trips_signed_and_unsigned_parts() {
        for luid in [
            (0i32, 0x0001_2345u32),
            (-1i32, 0xFFFF_FFFFu32),
            (0x1234_5678, 0x9ABC_DEF0),
        ] {
            let s = format_luid_id(luid);
            assert_eq!(parse_luid_id(&s), Some(luid));
        }
        assert_eq!(parse_luid_id("luid:4090"), None);
        assert_eq!(parse_luid_id("pci:00:01.0"), None);
    }

    #[test]
    fn utf16_description_decoding_trims_and_stops_at_nul() {
        let mut raw = [0u16; 16];
        for (i, b) in b" AMD Vega 6 ".iter().enumerate() {
            raw[i] = *b as u16;
        }
        raw[12] = 0;
        raw[13] = b'X' as u16; // trailing garbage after NUL must be ignored
        assert_eq!(decode_utf16_nul(&raw), "AMD Vega 6");
    }
}
