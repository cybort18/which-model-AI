//! Native Linux Vulkan hardware GPU adapter discovery, `ash` device-local memory &
//! `VK_EXT_memory_budget` inspection, Linux `amdgpu` sysfs cross-referencing, and strict
//! software/CPU rasterizer exclusion (`llvmpipe`, `lavapipe`, `swiftshader`, `softpipe`).

use crate::bench::gpu_wgpu::is_software_vulkan_adapter;
use crate::platform::{
    GpuAdapterInfo, GpuComputeClass, GpuMemoryArchitecture, GpuVendor, PlatformError,
};
use ash::{ext, khr, vk};
use std::collections::HashSet;
use std::fs;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;

const TWO_GIB: u64 = 2 * 1024 * 1024 * 1024;

/// GPU memory counters read from Linux sysfs (`/sys/bus/pci/devices/<pci_bus_id>/mem_info_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SysfsGpuMem {
    pub vram_total: Option<u64>,
    pub vram_used: Option<u64>,
    pub gtt_total: Option<u64>,
}

fn read_sysfs_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

/// Reads Linux `amdgpu`-style memory counters from `<root>/sys/bus/pci/devices/<pci_bus_id>/`.
///
/// Rejects empty or path-traversal PCI bus IDs and returns `None` if none of the counters exist.
#[must_use]
pub fn read_sysfs_gpu_mem(pci_bus_id: &str, root: &Path) -> Option<SysfsGpuMem> {
    let trimmed = pci_bus_id.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains("..")
    {
        return None;
    }

    let devices_dir = root.join("sys/bus/pci/devices");
    let mut dev_dir = devices_dir.join(trimmed);
    if !dev_dir.is_dir() {
        let lower = trimmed.to_ascii_lowercase();
        let lower_dir = devices_dir.join(&lower);
        if lower_dir.is_dir() {
            dev_dir = lower_dir;
        } else {
            return None;
        }
    }

    let vram_total = read_sysfs_u64(&dev_dir.join("mem_info_vram_total"));
    let vram_used = read_sysfs_u64(&dev_dir.join("mem_info_vram_used"));
    let gtt_total = read_sysfs_u64(&dev_dir.join("mem_info_gtt_total"));

    if vram_total.is_none() && vram_used.is_none() && gtt_total.is_none() {
        None
    } else {
        Some(SysfsGpuMem {
            vram_total,
            vram_used,
            gtt_total,
        })
    }
}

struct VulkanHeapTelemetry {
    device_local_bytes: u64,
    host_heap_bytes: u64,
    vk_budget: Option<u64>,
    vk_usage: Option<u64>,
}

fn query_vulkan_memory_telemetry(
    adapter: &wgpu::Adapter,
    device_type: wgpu::DeviceType,
) -> VulkanHeapTelemetry {
    // SAFETY: `as_hal::<Vulkan>()` acquires an internal read lock on the Vulkan HAL adapter
    // without transferring ownership; all queried `ash` calls are read-only physical-device queries.
    let Some(hal_adapter) = (unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return VulkanHeapTelemetry {
            device_local_bytes: 0,
            host_heap_bytes: 0,
            vk_budget: None,
            vk_usage: None,
        };
    };

    let phd = hal_adapter.raw_physical_device();
    let caps = hal_adapter.physical_device_capabilities();
    let shared_instance = hal_adapter.shared_instance();
    let raw_instance = shared_instance.raw_instance();

    // SAFETY: `phd` belongs to `raw_instance`.
    let mem_props = unsafe { raw_instance.get_physical_device_memory_properties(phd) };
    let heap_count = (mem_props.memory_heap_count as usize).min(vk::MAX_MEMORY_HEAPS);
    let type_count = (mem_props.memory_type_count as usize).min(vk::MAX_MEMORY_TYPES);

    // G1: On discrete GPUs, prefer DEVICE_LOCAL heaps backing non-HOST_VISIBLE memory types so a
    // 256 MiB PCIe BAR aperture heap is never double-counted alongside dedicated VRAM on non-ReBAR
    // setups. On integrated/UMA GPUs, keep every DEVICE_LOCAL heap so a small BIOS carve-out never
    // hides a larger shared DEVICE_LOCAL | HOST_VISIBLE system-memory heap.
    let mut selected_heaps = [false; vk::MAX_MEMORY_HEAPS];
    if device_type == wgpu::DeviceType::IntegratedGpu {
        for (idx, heap) in mem_props.memory_heaps[..heap_count].iter().enumerate() {
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                selected_heaps[idx] = true;
            }
        }
    } else {
        let mut non_host_visible_device_local = [false; vk::MAX_MEMORY_HEAPS];
        for mem_type in &mem_props.memory_types[..type_count] {
            let heap_idx = mem_type.heap_index as usize;
            if heap_idx < heap_count
                && mem_props.memory_heaps[heap_idx]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                && mem_type
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !mem_type
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            {
                non_host_visible_device_local[heap_idx] = true;
            }
        }
        if non_host_visible_device_local[..heap_count]
            .iter()
            .any(|&v| v)
        {
            selected_heaps[..heap_count]
                .copy_from_slice(&non_host_visible_device_local[..heap_count]);
        } else if let Some((best_idx, _)) = mem_props.memory_heaps[..heap_count]
            .iter()
            .enumerate()
            .filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, h)| h.size)
        {
            selected_heaps[best_idx] = true;
        }
    }

    let mut device_local_bytes: u64 = 0;
    let mut host_heap_bytes: u64 = 0;
    let mut has_non_device_local_host = false;
    for (heap, &is_selected) in mem_props.memory_heaps[..heap_count]
        .iter()
        .zip(&selected_heaps[..heap_count])
    {
        if is_selected {
            device_local_bytes = device_local_bytes.saturating_add(heap.size);
        } else if !heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            host_heap_bytes = host_heap_bytes.saturating_add(heap.size);
            has_non_device_local_host = true;
        }
    }
    if device_type == wgpu::DeviceType::IntegratedGpu && !has_non_device_local_host {
        // When an APU marks its shared system-memory heap DEVICE_LOCAL | HOST_VISIBLE with no
        // separate non-DEVICE_LOCAL host heap, count those host-visible bytes as shared host pool.
        for mem_type in &mem_props.memory_types[..type_count] {
            let heap_idx = mem_type.heap_index as usize;
            if heap_idx < heap_count
                && mem_type
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                && mem_props.memory_heaps[heap_idx].size > host_heap_bytes
            {
                host_heap_bytes = mem_props.memory_heaps[heap_idx].size;
            }
        }
    }

    // G2: Query VK_EXT_memory_budget using the exact same selected heap mask, guarding Vulkan 1.0
    // hosts that lack both VK_KHR_get_physical_device_properties2 and Vulkan 1.1+ core dispatch.
    let (vk_budget, vk_usage) = if caps.supports_extension(ext::memory_budget::NAME) {
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mem_props2 =
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);

        let queried = if shared_instance
            .extensions()
            .contains(&khr::get_physical_device_properties2::NAME)
        {
            let khr_props2 = khr::get_physical_device_properties2::Instance::new(
                shared_instance.entry(),
                raw_instance,
            );
            // SAFETY: `VK_KHR_get_physical_device_properties2` is enabled on `shared_instance`
            // and `mem_props2` points to stack-pinned `budget_props`.
            unsafe { khr_props2.get_physical_device_memory_properties2(phd, &mut mem_props2) };
            true
        } else if shared_instance.instance_api_version() >= vk::API_VERSION_1_1
            && caps.properties().api_version >= vk::API_VERSION_1_1
        {
            // SAFETY: Both instance and physical device expose Vulkan 1.1+.
            unsafe { raw_instance.get_physical_device_memory_properties2(phd, &mut mem_props2) };
            true
        } else {
            false
        };

        if queried {
            let mut total_budget: u64 = 0;
            let mut total_usage: u64 = 0;
            for ((&is_sel, &budget), &usage) in selected_heaps[..heap_count]
                .iter()
                .zip(&budget_props.heap_budget[..heap_count])
                .zip(&budget_props.heap_usage[..heap_count])
            {
                if is_sel {
                    total_budget = total_budget.saturating_add(budget);
                    total_usage = total_usage.saturating_add(usage);
                }
            }
            (
                (total_budget > 0).then_some(total_budget),
                Some(total_usage),
            )
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    VulkanHeapTelemetry {
        device_local_bytes,
        host_heap_bytes,
        vk_budget,
        vk_usage,
    }
}

fn probe_gpu_adapters_inner() -> Vec<GpuAdapterInfo> {
    let mut inst_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    inst_desc.backends = wgpu::Backends::VULKAN;
    inst_desc.flags = wgpu::InstanceFlags::empty();
    let instance = wgpu::Instance::new(inst_desc);

    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    if adapters.is_empty() {
        return Vec::new();
    }

    let mut seen_ids: HashSet<String> = HashSet::new();
    let mut results = Vec::new();
    let mut hw_ordinal: usize = 0;

    for adapter in &adapters {
        let info = adapter.get_info();
        if is_software_vulkan_adapter(info.device_type, info.vendor, info.device, &info.name) {
            continue;
        }

        // Advance `hw_ordinal` per non-software `enumerate_adapters` entry before deduplication
        // so `vk:<ordinal>:<vendor>:<device>` matches `select_matching_adapter_index` 1:1.
        let ordinal = hw_ordinal;
        hw_ordinal = hw_ordinal.saturating_add(1);

        let pci_bus_id = (!info.device_pci_bus_id.is_empty())
            .then(|| info.device_pci_bus_id.to_ascii_lowercase());
        let id = match pci_bus_id.as_deref() {
            Some(pci) => format!("pci:{pci}"),
            None => format!("vk:{ordinal}:{:04x}:{:04x}", info.vendor, info.device),
        };

        if !seen_ids.insert(id.clone()) {
            continue;
        }

        let mem = query_vulkan_memory_telemetry(adapter, info.device_type);
        let sysfs = pci_bus_id
            .as_deref()
            .and_then(|pci| read_sysfs_gpu_mem(pci, Path::new("/")));

        let memory_arch = match info.device_type {
            wgpu::DeviceType::IntegratedGpu => GpuMemoryArchitecture::UnifiedUma,
            wgpu::DeviceType::DiscreteGpu => GpuMemoryArchitecture::Discrete,
            wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => {
                if mem.device_local_bytes > TWO_GIB
                    && (mem.host_heap_bytes == 0 || mem.device_local_bytes != mem.host_heap_bytes)
                {
                    GpuMemoryArchitecture::Discrete
                } else {
                    GpuMemoryArchitecture::UnifiedUma
                }
            }
            wgpu::DeviceType::Cpu => continue,
        };

        let sysfs_vram_total = sysfs.and_then(|s| s.vram_total);
        let sysfs_vram_used = sysfs.and_then(|s| s.vram_used);
        let sysfs_gtt_total = sysfs.and_then(|s| s.gtt_total);

        let (
            dedicated_vram_bytes,
            shared_system_memory_bytes,
            local_budget_bytes,
            local_current_usage_bytes,
        ) = match memory_arch {
            GpuMemoryArchitecture::Discrete => {
                let ded = sysfs_vram_total.unwrap_or(mem.device_local_bytes);
                let budget = mem.vk_budget.unwrap_or(ded);
                let usage = mem.vk_usage.or(sysfs_vram_used).unwrap_or(0);
                (ded, 0, budget, usage)
            }
            GpuMemoryArchitecture::UnifiedUma => {
                let ded = sysfs_vram_total.unwrap_or(0);
                let shared = sysfs_gtt_total.unwrap_or(mem.host_heap_bytes);
                // B3: On Mesa RADV APUs `wgpu-hal` strips `VK_EXT_memory_budget` (`vk_budget` is
                // `None`), so incorporate `sysfs_gtt_total` (or fall back to `0` when only a
                // <= 2 GiB BIOS carve-out is reported alongside larger host heap) so usable UMA
                // memory never collapses to the ~512 MiB carve-out.
                let budget = match mem.vk_budget {
                    Some(b) if b > 0 => b,
                    _ => {
                        if let Some(gtt) = sysfs_gtt_total {
                            ded.saturating_add(gtt)
                        } else if mem.device_local_bytes <= TWO_GIB
                            && mem.host_heap_bytes > mem.device_local_bytes
                        {
                            0
                        } else {
                            mem.device_local_bytes
                        }
                    }
                };
                let usage = mem.vk_usage.or(sysfs_vram_used).unwrap_or(0);
                (ded, shared, budget, usage)
            }
        };

        let vendor = GpuVendor::from_pci_vendor_id(info.vendor);
        let compute_class = GpuComputeClass::infer(vendor, memory_arch, &info.name);

        results.push(GpuAdapterInfo {
            id,
            adapter_luid: None,
            name: info.name,
            vendor,
            vendor_id: info.vendor,
            device_id: info.device,
            memory_arch,
            compute_class,
            dedicated_vram_bytes,
            shared_system_memory_bytes,
            local_budget_bytes,
            local_current_usage_bytes,
            non_local_budget_bytes: 0,
            is_high_performance_preferred: false,
        });
    }

    if let Some((best_idx, _)) = results.iter().enumerate().max_by_key(|(_, gpu)| {
        let is_discrete = matches!(gpu.memory_arch, GpuMemoryArchitecture::Discrete);
        (is_discrete, gpu.usable_local_vram_bytes())
    }) {
        results[best_idx].is_high_performance_preferred = true;
    }

    results
}

/// Enumerates hardware GPUs on Linux via Vulkan (`wgpu` + `ash` + sysfs), strictly excluding
/// software/CPU rasterizers and degrading cleanly to `Ok(Vec::new())` if `libvulkan.so.1` or
/// hardware ICDs are absent.
pub fn probe_gpu_adapters() -> Result<Vec<GpuAdapterInfo>, PlatformError> {
    match catch_unwind(AssertUnwindSafe(probe_gpu_adapters_inner)) {
        Ok(adapters) => Ok(adapters),
        Err(_) => Ok(Vec::new()),
    }
}
