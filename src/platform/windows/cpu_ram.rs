//! Native Win32 CPU topology, L3 cache, hybrid P/E-core detection, `__cpuid` brand/SIMD
//! probing, physical RAM telemetry, and physical P-core thread pinning.
//!
//! All Win32 API signatures are verified against `windows = "0.62.2"` and Microsoft Learn
//! (`docs/research_windows_hw.md` §2.4).

use crate::platform::{CpuInfo, MemoryInfo, PlatformError};
use std::collections::HashSet;
use std::mem::{align_of, offset_of, size_of, size_of_val};
use std::ptr::addr_of;
use windows::Win32::Foundation::ERROR_INSUFFICIENT_BUFFER;
use windows::Win32::System::SystemInformation::{
    CACHE_RELATIONSHIP, CacheData, CacheUnified, GROUP_AFFINITY, GetLogicalProcessorInformationEx,
    GlobalMemoryStatusEx, LOGICAL_PROCESSOR_RELATIONSHIP, MEMORYSTATUSEX, PROCESSOR_RELATIONSHIP,
    RelationCache, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
};
use windows::Win32::System::Threading::{GetCurrentThread, SetThreadGroupAffinity};

// Compile-time guarantees that a `Vec<u64>` backing buffer satisfies the alignment of
// `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` and every variable-length variant payload we read.
const _: () = {
    assert!(align_of::<u64>() >= align_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>());
    assert!(align_of::<u64>() >= align_of::<PROCESSOR_RELATIONSHIP>());
    assert!(align_of::<u64>() >= align_of::<CACHE_RELATIONSHIP>());
    assert!(align_of::<u64>() >= align_of::<GROUP_AFFINITY>());
    assert!(
        offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous)
            .is_multiple_of(align_of::<PROCESSOR_RELATIONSHIP>())
    );
    assert!(
        offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous)
            .is_multiple_of(align_of::<CACHE_RELATIONSHIP>())
    );
};

const INFO_EX_ALIGN: usize = align_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
const INFO_EX_HEADER_SIZE: usize = {
    let rel_end = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Relationship)
        + size_of::<LOGICAL_PROCESSOR_RELATIONSHIP>();
    let size_end = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Size) + size_of::<u32>();
    if rel_end > size_end {
        rel_end
    } else {
        size_end
    }
};

/// Single physical core's primary logical processor `(processor_group, single_bit_mask)`
/// used to pin benchmark workers one-per-physical-P-core without SMT sibling contention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CoreAffinity {
    pub group: u16,
    pub mask: usize,
}

/// Best-effort pinning of the current worker thread to a specific physical core's primary
/// hardware thread via `SetThreadGroupAffinity`. Returns `true` if Windows applied the mask.
pub fn pin_current_thread(affinity: CoreAffinity) -> bool {
    if affinity.mask == 0 {
        return false;
    }
    let group_affinity = GROUP_AFFINITY {
        Mask: affinity.mask,
        Group: affinity.group,
        Reserved: [0; 3],
    };
    // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle and `group_affinity` lives
    // for the duration of the FFI call. Returns `false` instead of failing if restricted by OS
    // or job-object affinity policies.
    unsafe { SetThreadGroupAffinity(GetCurrentThread(), &group_affinity, None).as_bool() }
}

/// Queries OS-visible physical RAM (`ullTotalPhys`, `ullAvailPhys`) via `GlobalMemoryStatusEx`.
pub fn probe_memory_info() -> Result<MemoryInfo, PlatformError> {
    let mut mem = MEMORYSTATUSEX {
        dwLength: size_of::<MEMORYSTATUSEX>() as u32,
        ..Default::default()
    };
    // SAFETY: `mem.dwLength` is initialized to exact `size_of::<MEMORYSTATUSEX>()` per Win32 spec.
    unsafe { GlobalMemoryStatusEx(&mut mem) }
        .map_err(|e| PlatformError::ProbeFailed(format!("GlobalMemoryStatusEx failed: {e}")))?;

    Ok(MemoryInfo {
        total_phys_bytes: mem.ullTotalPhys,
        avail_phys_bytes: mem.ullAvailPhys,
    })
}

/// Internal parsed Win32 processor topology.
#[derive(Debug, Clone)]
pub struct Win32Topology {
    pub physical_cores: u32,
    pub p_cores: u32,
    pub e_cores: u32,
    pub logical_threads: u32,
    pub l3_cache_bytes: u64,
    pub p_core_affinities: Vec<CoreAffinity>,
}

/// Queries physical cores, P/E-core split via `EfficiencyClass`, logical threads, total unique
/// L3 cache size across CCDs/CCXs, and per-P-core thread affinities.
pub fn probe_topology() -> Result<Win32Topology, PlatformError> {
    let (core_buf, core_len) = query_processor_info_raw(RelationProcessorCore)?;
    let (physical_cores, p_cores, e_cores, logical_threads, p_core_affinities) =
        parse_processor_cores(&core_buf, core_len)?;

    let (cache_buf, cache_len) = query_processor_info_raw(RelationCache)?;
    let l3_cache_bytes = parse_l3_cache_bytes(&cache_buf, cache_len)?;

    Ok(Win32Topology {
        physical_cores,
        p_cores,
        e_cores,
        logical_threads,
        l3_cache_bytes,
        p_core_affinities,
    })
}

/// Returns ordered physical P-core primary thread affinities for pinning benchmark workers.
pub fn probe_p_core_affinities() -> Result<Vec<CoreAffinity>, PlatformError> {
    Ok(probe_topology()?.p_core_affinities)
}

/// Probes complete [`CpuInfo`] combining Win32 topology, `__cpuid` brand string, and runtime SIMD flags.
pub fn probe_cpu_info() -> Result<CpuInfo, PlatformError> {
    let topo = probe_topology()?;
    let brand = probe_cpu_brand_string();
    let simd = detect_runtime_simd();

    Ok(CpuInfo {
        brand,
        physical_cores: topo.physical_cores,
        p_cores: topo.p_cores,
        e_cores: topo.e_cores,
        logical_threads: topo.logical_threads,
        l3_cache_bytes: topo.l3_cache_bytes,
        has_avx2: simd.has_avx2,
        has_fma: simd.has_fma,
        has_avx512: simd.has_avx512,
        has_vnni: simd.has_vnni,
        has_neon: simd.has_neon,
    })
}

/// Two-call pattern for `GetLogicalProcessorInformationEx` returning an 8-byte-aligned buffer
/// (`Vec<u64>`) plus the exact valid byte length.
fn query_processor_info_raw(
    relationship: LOGICAL_PROCESSOR_RELATIONSHIP,
) -> Result<(Vec<u64>, usize), PlatformError> {
    let insufficient_hresult = ERROR_INSUFFICIENT_BUFFER.to_hresult();
    let mut required_bytes: u32 = 0;

    for _attempt in 0..3 {
        // Call 1: determine required byte length.
        // SAFETY: Passing `None` buffer with `&mut required_bytes` is the documented size query.
        let size_res =
            unsafe { GetLogicalProcessorInformationEx(relationship, None, &mut required_bytes) };
        match size_res {
            Ok(()) => {
                if required_bytes == 0 {
                    return Ok((Vec::new(), 0));
                }
            }
            Err(e) if e.code() == insufficient_hresult => {}
            Err(e) => {
                return Err(PlatformError::ProbeFailed(format!(
                    "GetLogicalProcessorInformationEx size query failed: {e}"
                )));
            }
        }

        if required_bytes == 0 {
            return Ok((Vec::new(), 0));
        }

        let u64_len = (required_bytes as usize).div_ceil(size_of::<u64>());
        let mut buf = vec![0u64; u64_len];
        let mut returned_bytes = required_bytes;

        // Call 2: populate the 8-byte-aligned buffer.
        // SAFETY: `buf` is 8-byte aligned (>= align_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>())
        // and has capacity >= `returned_bytes` bytes.
        let fill_res = unsafe {
            GetLogicalProcessorInformationEx(
                relationship,
                Some(
                    buf.as_mut_ptr()
                        .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(),
                ),
                &mut returned_bytes,
            )
        };
        match fill_res {
            Ok(()) => {
                let valid_len = (returned_bytes as usize).min(buf.len() * size_of::<u64>());
                return Ok((buf, valid_len));
            }
            Err(e) if e.code() == insufficient_hresult => {
                required_bytes = returned_bytes;
                continue;
            }
            Err(e) => {
                return Err(PlatformError::ProbeFailed(format!(
                    "GetLogicalProcessorInformationEx data query failed: {e}"
                )));
            }
        }
    }

    Err(PlatformError::ProbeFailed(
        "GetLogicalProcessorInformationEx buffer size did not stabilize".to_owned(),
    ))
}

struct CoreRecord {
    efficiency_class: u8,
    logical_count: u32,
    primary_affinity: Option<CoreAffinity>,
}

fn parse_processor_cores(
    buf: &[u64],
    byte_len: usize,
) -> Result<(u32, u32, u32, u32, Vec<CoreAffinity>), PlatformError> {
    let byte_len = byte_len.min(size_of_val(buf));
    let base = buf.as_ptr().cast::<u8>();
    const PROC_HEADER_MIN: usize = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous)
        + offset_of!(PROCESSOR_RELATIONSHIP, GroupMask);
    let mut offset = 0usize;
    let mut records = Vec::new();

    while byte_len.saturating_sub(offset) >= INFO_EX_HEADER_SIZE {
        if !offset.is_multiple_of(INFO_EX_ALIGN) {
            break;
        }
        // SAFETY:
        // - `buf` is aligned to `align_of::<u64>() >= INFO_EX_ALIGN` and `offset % INFO_EX_ALIGN == 0`.
        // - `byte_len - offset >= INFO_EX_HEADER_SIZE` ensures `Relationship` and `Size` lie within
        //   `buf`. We project fields strictly via raw pointers (`addr_of!`) and NEVER construct an
        //   `&SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` over a shorter variable-length record.
        let rec_ptr = unsafe { base.add(offset) }.cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        let relationship = unsafe { addr_of!((*rec_ptr).Relationship).read() };
        let record_size = unsafe { addr_of!((*rec_ptr).Size).read() } as usize;
        if record_size < INFO_EX_HEADER_SIZE || record_size > byte_len - offset {
            break;
        }

        if relationship == RelationProcessorCore && record_size >= PROC_HEADER_MIN {
            // SAFETY: `relationship` is `RelationProcessorCore` and `record_size >= PROC_HEADER_MIN`
            // guarantees `EfficiencyClass`, `GroupCount`, and the start of `GroupMask` lie strictly
            // within this aligned record inside `buf`.
            let proc_ptr = unsafe { addr_of!((*rec_ptr).Anonymous.Processor) };
            let efficiency_class = unsafe { addr_of!((*proc_ptr).EfficiencyClass).read() };
            let group_count = unsafe { addr_of!((*proc_ptr).GroupCount).read() } as usize;
            let max_groups_in_record =
                (record_size - PROC_HEADER_MIN) / size_of::<GROUP_AFFINITY>();
            let safe_group_count = group_count.min(max_groups_in_record);
            let groups_ptr = unsafe { addr_of!((*proc_ptr).GroupMask) }.cast::<GROUP_AFFINITY>();

            let mut logical_count = 0u32;
            let mut primary_affinity = None;
            for idx in 0..safe_group_count {
                // SAFETY: `idx < safe_group_count <= max_groups_in_record` keeps every
                // `GROUP_AFFINITY` read strictly within `[offset, offset + record_size)` and aligned.
                let g = unsafe { groups_ptr.add(idx).read() };
                logical_count = logical_count.saturating_add(g.Mask.count_ones());
                if primary_affinity.is_none() && g.Mask != 0 {
                    let first_bit = g.Mask.trailing_zeros();
                    primary_affinity = Some(CoreAffinity {
                        group: g.Group,
                        mask: 1usize << first_bit,
                    });
                }
            }

            records.push(CoreRecord {
                efficiency_class,
                logical_count: logical_count.max(1),
                primary_affinity,
            });
        }

        offset += record_size;
    }

    if records.is_empty() {
        return Err(PlatformError::ProbeFailed(
            "GetLogicalProcessorInformationEx returned zero RelationProcessorCore records"
                .to_owned(),
        ));
    }

    let physical_cores = records.len() as u32;
    let logical_threads: u32 = records.iter().map(|r| r.logical_count).sum();

    let min_eff = records
        .iter()
        .map(|r| r.efficiency_class)
        .min()
        .unwrap_or(0);
    let max_eff = records
        .iter()
        .map(|r| r.efficiency_class)
        .max()
        .unwrap_or(0);

    let (p_cores, e_cores, p_core_affinities) = if max_eff > min_eff {
        // Heterogeneous CPU (e.g., Intel hybrid P-cores + E-cores): higher EfficiencyClass = P-core.
        let p_affs: Vec<CoreAffinity> = records
            .iter()
            .filter(|r| r.efficiency_class == max_eff)
            .filter_map(|r| r.primary_affinity)
            .collect();
        let p_count = records
            .iter()
            .filter(|r| r.efficiency_class == max_eff)
            .count() as u32;
        let e_count = physical_cores.saturating_sub(p_count);
        (p_count, e_count, p_affs)
    } else {
        // Homogeneous CPU (e.g., AMD Ryzen 3 5300U): all physical cores are P-cores.
        let p_affs: Vec<CoreAffinity> = records.iter().filter_map(|r| r.primary_affinity).collect();
        (physical_cores, 0, p_affs)
    };

    Ok((
        physical_cores,
        p_cores,
        e_cores,
        logical_threads,
        p_core_affinities,
    ))
}

fn parse_l3_cache_bytes(buf: &[u64], byte_len: usize) -> Result<u64, PlatformError> {
    let byte_len = byte_len.min(size_of_val(buf));
    let base = buf.as_ptr().cast::<u8>();
    const CACHE_RECORD_MIN: usize = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous)
        + size_of::<CACHE_RELATIONSHIP>();
    let mut offset = 0usize;
    let mut seen_slices: HashSet<Vec<(u16, usize)>> = HashSet::new();
    let mut total_l3_bytes = 0u64;

    while byte_len.saturating_sub(offset) >= INFO_EX_HEADER_SIZE {
        if !offset.is_multiple_of(INFO_EX_ALIGN) {
            break;
        }
        // SAFETY:
        // - `buf` is aligned to `align_of::<u64>() >= INFO_EX_ALIGN` and `offset % INFO_EX_ALIGN == 0`.
        // - `byte_len - offset >= INFO_EX_HEADER_SIZE` ensures `Relationship` and `Size` lie within
        //   `buf`. We never construct `&SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX`.
        let rec_ptr = unsafe { base.add(offset) }.cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        let relationship = unsafe { addr_of!((*rec_ptr).Relationship).read() };
        let record_size = unsafe { addr_of!((*rec_ptr).Size).read() } as usize;
        if record_size < INFO_EX_HEADER_SIZE || record_size > byte_len - offset {
            break;
        }

        if relationship == RelationCache && record_size >= CACHE_RECORD_MIN {
            // SAFETY: `relationship == RelationCache` and `record_size >= CACHE_RECORD_MIN`
            // guarantees all `size_of::<CACHE_RELATIONSHIP>()` bytes lie strictly inside `buf`
            // at an aligned offset.
            let cache_ptr = unsafe { addr_of!((*rec_ptr).Anonymous.Cache) };
            let level = unsafe { addr_of!((*cache_ptr).Level).read() };
            let cache_type = unsafe { addr_of!((*cache_ptr).Type).read() };
            let cache_size = unsafe { addr_of!((*cache_ptr).CacheSize).read() };
            if level == 3 && (cache_type == CacheUnified || cache_type == CacheData) {
                // GroupCount == 0 indicates the single legacy `GroupMask` union member;
                // GroupCount >= 1 means `GroupMasks[0..GroupCount]` follows inline in the record.
                let raw_group_count = unsafe { addr_of!((*cache_ptr).GroupCount).read() } as usize;
                let max_groups_in_record =
                    1 + (record_size - CACHE_RECORD_MIN) / size_of::<GROUP_AFFINITY>();
                let safe_group_count = raw_group_count.max(1).min(max_groups_in_record);
                let groups_ptr =
                    unsafe { addr_of!((*cache_ptr).Anonymous.GroupMask) }.cast::<GROUP_AFFINITY>();
                let mut slice_key = Vec::with_capacity(safe_group_count);
                for idx in 0..safe_group_count {
                    // SAFETY: `idx < safe_group_count <= max_groups_in_record` keeps every
                    // `GROUP_AFFINITY` read strictly within `[offset, offset + record_size)` and aligned.
                    let g = unsafe { groups_ptr.add(idx).read() };
                    if g.Mask != 0 {
                        slice_key.push((g.Group, g.Mask));
                    }
                }
                slice_key.sort_unstable();
                slice_key.dedup();
                // Deduplicate physical L3 slices by canonical sorted group-mask list so a single
                // >64-thread L3 spanning multiple processor groups is counted once, while distinct
                // CCD/CCX slices are summed.
                if !slice_key.is_empty() && seen_slices.insert(slice_key) {
                    total_l3_bytes = total_l3_bytes.saturating_add(cache_size as u64);
                }
            }
        }

        offset += record_size;
    }

    Ok(total_l3_bytes)
}

#[derive(Debug, Clone, Copy, Default)]
struct RuntimeSimd {
    has_avx2: bool,
    has_fma: bool,
    has_avx512: bool,
    has_vnni: bool,
    has_neon: bool,
}

fn detect_runtime_simd() -> RuntimeSimd {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        RuntimeSimd {
            has_avx2: std::arch::is_x86_feature_detected!("avx2"),
            has_fma: std::arch::is_x86_feature_detected!("fma"),
            has_avx512: std::arch::is_x86_feature_detected!("avx512f"),
            has_vnni: std::arch::is_x86_feature_detected!("avx512vnni")
                || std::arch::is_x86_feature_detected!("avxvnni"),
            has_neon: false,
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        RuntimeSimd {
            has_avx2: false,
            has_fma: false,
            has_avx512: false,
            has_vnni: false,
            has_neon: true,
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        RuntimeSimd::default()
    }
}

/// Reads the 48-byte processor brand string directly from x86 `__cpuid(0x80000002..=0x80000004)`.
pub fn probe_cpu_brand_string() -> String {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::__cpuid;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::__cpuid;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let max_ext = __cpuid(0x8000_0000).eax;
        if max_ext >= 0x8000_0004 {
            let mut bytes = [0u8; 48];
            for (i, leaf) in [0x8000_0002u32, 0x8000_0003u32, 0x8000_0004u32]
                .into_iter()
                .enumerate()
            {
                let res = __cpuid(leaf);
                let off = i * 16;
                bytes[off..off + 4].copy_from_slice(&res.eax.to_le_bytes());
                bytes[off + 4..off + 8].copy_from_slice(&res.ebx.to_le_bytes());
                bytes[off + 8..off + 12].copy_from_slice(&res.ecx.to_le_bytes());
                bytes[off + 12..off + 16].copy_from_slice(&res.edx.to_le_bytes());
            }
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            let raw = String::from_utf8_lossy(&bytes[..end]);
            let cleaned: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
            if !cleaned.is_empty() {
                return cleaned;
            }
        }
    }

    "Unknown CPU".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::addr_of_mut;
    use windows::Win32::System::SystemInformation::PROCESSOR_CACHE_TYPE;

    /// Builds an exact-size 48-byte `RelationProcessorCore` record (`< 80 B` full union size!).
    fn make_proc_core_record(efficiency_class: u8, group: u16, mask: usize) -> [u64; 6] {
        const REC_SIZE: usize = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous)
            + size_of::<PROCESSOR_RELATIONSHIP>();
        const _: () = assert!(REC_SIZE == 48);

        let mut words = [0u64; 6];
        let base = words.as_mut_ptr().cast::<u8>();
        let rec_ptr = base.cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        unsafe {
            addr_of_mut!((*rec_ptr).Relationship).write(RelationProcessorCore);
            addr_of_mut!((*rec_ptr).Size).write(REC_SIZE as u32);
            let proc_ptr = addr_of_mut!((*rec_ptr).Anonymous.Processor);
            addr_of_mut!((*proc_ptr).EfficiencyClass).write(efficiency_class);
            addr_of_mut!((*proc_ptr).GroupCount).write(1);
            let gm_ptr = addr_of_mut!((*proc_ptr).GroupMask).cast::<GROUP_AFFINITY>();
            gm_ptr.write(GROUP_AFFINITY {
                Mask: mask,
                Group: group,
                Reserved: [0; 3],
            });
        }
        words
    }

    /// Builds an exact-size 56-byte `RelationCache` record (`< 80 B` full union size!).
    fn make_cache_record(
        level: u8,
        cache_type: PROCESSOR_CACHE_TYPE,
        cache_size: u32,
        group: u16,
        mask: usize,
    ) -> [u64; 7] {
        const REC_SIZE: usize = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous)
            + size_of::<CACHE_RELATIONSHIP>();
        const _: () = assert!(REC_SIZE == 56);

        let mut words = [0u64; 7];
        let base = words.as_mut_ptr().cast::<u8>();
        let rec_ptr = base.cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        unsafe {
            addr_of_mut!((*rec_ptr).Relationship).write(RelationCache);
            addr_of_mut!((*rec_ptr).Size).write(REC_SIZE as u32);
            let cache_ptr = addr_of_mut!((*rec_ptr).Anonymous.Cache);
            addr_of_mut!((*cache_ptr).Level).write(level);
            addr_of_mut!((*cache_ptr).Type).write(cache_type);
            addr_of_mut!((*cache_ptr).CacheSize).write(cache_size);
            addr_of_mut!((*cache_ptr).Anonymous.GroupMask).write(GROUP_AFFINITY {
                Mask: mask,
                Group: group,
                Reserved: [0; 3],
            });
        }
        words
    }

    #[test]
    fn parse_processor_cores_handles_exact_48b_trailing_record_and_hybrid_pe() {
        // Single exact 48-byte buffer (strictly smaller than 80 B full struct!) + oversized byte_len clamping
        let single = make_proc_core_record(0, 0, 0b11);
        let (phys, p, e, logical, affs) =
            parse_processor_cores(&single, 1024).expect("48B single record parses cleanly");
        assert_eq!((phys, p, e, logical), (1, 1, 0, 2));
        assert_eq!(affs, vec![CoreAffinity { group: 0, mask: 1 }]);

        // Hybrid 2 P-core (eff=1, SMT 2T each) + 2 E-core (eff=0, 1T each) ending on exact 48B boundary
        let mut buf = Vec::new();
        buf.extend_from_slice(&make_proc_core_record(1, 0, 0b0000_0011));
        buf.extend_from_slice(&make_proc_core_record(1, 0, 0b0000_1100));
        buf.extend_from_slice(&make_proc_core_record(0, 0, 0b0001_0000));
        buf.extend_from_slice(&make_proc_core_record(0, 0, 0b0010_0000));
        let (phys, p, e, logical, affs) =
            parse_processor_cores(&buf, size_of_val(buf.as_slice())).expect("hybrid records");
        assert_eq!((phys, p, e, logical), (4, 2, 2, 6));
        assert_eq!(
            affs,
            vec![
                CoreAffinity {
                    group: 0,
                    mask: 0b0001
                },
                CoreAffinity {
                    group: 0,
                    mask: 0b0100
                },
            ]
        );
    }

    #[test]
    fn parse_l3_cache_handles_exact_56b_trailing_record_and_dedups_slices() {
        // Single exact 56-byte buffer (< 80 B full struct) + oversized byte_len clamping
        let single = make_cache_record(3, CacheUnified, 4 * 1024 * 1024, 0, 0xFF);
        let bytes = parse_l3_cache_bytes(&single, 4096).expect("56B single cache record");
        assert_eq!(bytes, 4 * 1024 * 1024);

        // Two duplicate CCD0 L3 slices + one distinct CCD1 L3 slice + one L2 cache (ignored)
        let mut buf = Vec::new();
        buf.extend_from_slice(&make_cache_record(2, CacheUnified, 512 * 1024, 0, 0x03));
        buf.extend_from_slice(&make_cache_record(
            3,
            CacheUnified,
            32 * 1024 * 1024,
            0,
            0x00FF,
        ));
        buf.extend_from_slice(&make_cache_record(
            3,
            CacheData,
            32 * 1024 * 1024,
            0,
            0x00FF,
        )); // dup mask
        buf.extend_from_slice(&make_cache_record(
            3,
            CacheUnified,
            32 * 1024 * 1024,
            0,
            0xFF00,
        )); // CCD1
        let total = parse_l3_cache_bytes(&buf, size_of_val(buf.as_slice())).expect("multi-CCD L3");
        assert_eq!(total, 64 * 1024 * 1024);

        // Single L3 slice spanning 2 processor groups (GroupCount = 2 -> 56 + 16 = 72 B record):
        // must be counted ONCE, and a reordered duplicate must also deduplicate cleanly.
        let rec_size_2g = offset_of!(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Anonymous)
            + size_of::<CACHE_RELATIONSHIP>()
            + size_of::<GROUP_AFFINITY>();
        assert_eq!(rec_size_2g, 72);
        let mut multi_g = [0u64; 18]; // two 72-byte records
        for (rec_idx, (g0, g1)) in [(0u16, 1u16), (1u16, 0u16)].into_iter().enumerate() {
            unsafe {
                let rec_ptr = multi_g
                    .as_mut_ptr()
                    .cast::<u8>()
                    .add(rec_idx * rec_size_2g)
                    .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
                addr_of_mut!((*rec_ptr).Relationship).write(RelationCache);
                addr_of_mut!((*rec_ptr).Size).write(rec_size_2g as u32);
                let cache_ptr = addr_of_mut!((*rec_ptr).Anonymous.Cache);
                addr_of_mut!((*cache_ptr).Level).write(3);
                addr_of_mut!((*cache_ptr).Type).write(CacheUnified);
                addr_of_mut!((*cache_ptr).CacheSize).write(128 * 1024 * 1024);
                addr_of_mut!((*cache_ptr).GroupCount).write(2);
                let gm_ptr =
                    addr_of_mut!((*cache_ptr).Anonymous.GroupMask).cast::<GROUP_AFFINITY>();
                gm_ptr.add(0).write(GROUP_AFFINITY {
                    Mask: 0xFFFF,
                    Group: g0,
                    Reserved: [0; 3],
                });
                gm_ptr.add(1).write(GROUP_AFFINITY {
                    Mask: 0xFFFF,
                    Group: g1,
                    Reserved: [0; 3],
                });
            }
        }
        let multi_g_total =
            parse_l3_cache_bytes(&multi_g, size_of_val(&multi_g)).expect("multi-group single L3");
        assert_eq!(multi_g_total, 128 * 1024 * 1024);
    }

    #[test]
    fn parsers_safely_stop_on_zero_size_truncated_and_unaligned_malformed_records() {
        // Zero-size record must terminate immediately (never infinite-loop)
        let zero_buf = [0u64; 8];
        assert!(parse_processor_cores(&zero_buf, 64).is_err());
        assert_eq!(parse_l3_cache_bytes(&zero_buf, 64).unwrap(), 0);

        // Truncated RelationCache (Size = 40 < 56) must be skipped safely without OOB read
        let mut trunc_cache = make_cache_record(3, CacheUnified, 16 * 1024 * 1024, 0, 0xFF);
        let rec_ptr = trunc_cache
            .as_mut_ptr()
            .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        unsafe { addr_of_mut!((*rec_ptr).Size).write(40) };
        assert_eq!(parse_l3_cache_bytes(&trunc_cache, 40).unwrap(), 0);

        // Truncated RelationProcessorCore (Size = 24 < PROC_HEADER_MIN) skipped safely
        let mut trunc_proc = make_proc_core_record(0, 0, 0b11);
        let p_ptr = trunc_proc
            .as_mut_ptr()
            .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        unsafe { addr_of_mut!((*p_ptr).Size).write(24) };
        assert!(parse_processor_cores(&trunc_proc, 24).is_err());

        // Malformed GroupCount=99 inside valid 48B record must clamp to 1 group, never read OOB
        let mut bad_groups = make_proc_core_record(0, 0, 0b1100);
        let bg_ptr = bad_groups
            .as_mut_ptr()
            .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        unsafe {
            let proc_ptr = addr_of_mut!((*bg_ptr).Anonymous.Processor);
            addr_of_mut!((*proc_ptr).GroupCount).write(99);
        }
        let (phys, p, e, logical, affs) =
            parse_processor_cores(&bad_groups, 48).expect("clamped group count");
        assert_eq!((phys, p, e, logical), (1, 1, 0, 2));
        assert_eq!(
            affs,
            vec![CoreAffinity {
                group: 0,
                mask: 0b0100
            }]
        );

        // Unaligned record step (Size = 12): first record skipped, next offset=12 fails alignment check
        let mut unaligned = [0u64; 12];
        let u_ptr = unaligned
            .as_mut_ptr()
            .cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>();
        unsafe {
            addr_of_mut!((*u_ptr).Relationship).write(RelationCache);
            addr_of_mut!((*u_ptr).Size).write(12);
        }
        assert_eq!(parse_l3_cache_bytes(&unaligned, 96).unwrap(), 0);
        assert!(parse_processor_cores(&unaligned, 96).is_err());
    }
}
