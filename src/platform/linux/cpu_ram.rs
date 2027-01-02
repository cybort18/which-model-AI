//! Linux `/proc` and `/sys` CPU topology, hybrid P/E-core, cgroup v2/v1 memory & CPU quota,
//! L3 cache (with safe `0` fallback), shared `x86_cpuid` brand/SIMD probing, and `sched_setaffinity`
//! worker thread pinning.
//!
//! All `/proc` and `/sys` parsers are parameterized over `&str` or `root: &Path` so unit tests can
//! deterministically verify every edge case on both Windows and Linux.

use crate::platform::x86_cpuid::{detect_runtime_simd, probe_cpu_brand_string};
use crate::platform::{CpuInfo, MemoryInfo, PlatformError};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

/// `PAGE_SIZE`-aligned `i64::MAX` (`0x7FFF_FFFF_FFFF_F000`) used by Linux cgroup v1 as the
/// unlimited `memory.limit_in_bytes` sentinel.
const CGROUP_V1_UNLIMITED_SENTINEL: u64 = 9_223_372_036_854_771_712;

/// Hard upper bound on a single range expansion in `parse_cpulist` to avoid runaway allocations
/// on malformed sysfs strings.
const MAX_CPULIST_RANGE_SPAN: u32 = 65_536;

/// Parsed Linux CPU topology, hybrid P/E-core split, L3 cache total, and ordered P-core CPU IDs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinuxTopology {
    pub physical_cores: u32,
    pub p_cores: u32,
    pub e_cores: u32,
    pub logical_threads: u32,
    pub l3_cache_bytes: u64,
    pub p_core_affinities: Vec<usize>,
}

/// Best-effort pinning of the current worker thread to a specific logical CPU ID via
/// `sched_setaffinity(0, ...)`. Returns `true` if Linux applied the affinity mask.
pub fn pin_current_thread(cpu_id: usize) -> bool {
    #[cfg(target_os = "linux")]
    {
        if cpu_id >= libc::CPU_SETSIZE as usize {
            return false;
        }
        // SAFETY: `cpu_id` is bounds-checked `< CPU_SETSIZE`, `set` is zero-initialized,
        // and `sched_setaffinity(0, ...)` targets only the calling thread.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            libc::CPU_SET(cpu_id, &mut set);
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu_id;
        false
    }
}

#[cfg(target_os = "linux")]
fn current_thread_affinity_cpus() -> Option<Vec<u32>> {
    // SAFETY: `set` is zero-initialized and passed to `sched_getaffinity` for PID 0
    // (current thread) with exact `size_of::<libc::cpu_set_t>()`.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return None;
        }
        let mut cpus = Vec::new();
        for cpu in 0..(libc::CPU_SETSIZE as usize) {
            if libc::CPU_ISSET(cpu, &set) {
                cpus.push(cpu as u32);
            }
        }
        if cpus.is_empty() { None } else { Some(cpus) }
    }
}

#[cfg(not(target_os = "linux"))]
fn current_thread_affinity_cpus() -> Option<Vec<u32>> {
    None
}

/// Probes host & container physical RAM telemetry on the live system (`/`).
pub fn probe_memory_info() -> Result<MemoryInfo, PlatformError> {
    probe_memory_info_at(Path::new("/"))
}

/// Probes physical RAM telemetry under a custom filesystem `root` (`/proc/meminfo` + cgroup v2/v1).
pub fn probe_memory_info_at(root: &Path) -> Result<MemoryInfo, PlatformError> {
    let meminfo_path = root.join("proc/meminfo");
    let meminfo_raw = fs::read_to_string(&meminfo_path).map_err(|e| {
        PlatformError::ProbeFailed(format!("Failed to read {}: {e}", meminfo_path.display()))
    })?;
    let host = parse_proc_meminfo(&meminfo_raw)?;

    let cgroup_raw = fs::read_to_string(root.join("proc/self/cgroup")).ok();
    let parsed_cg = cgroup_raw.as_deref().map(parse_proc_self_cgroup);

    if let Some(ref cg) = parsed_cg
        && let Some(mem) = apply_cgroup_memory_limits(root, host, cg)
    {
        return Ok(mem);
    }

    Ok(host)
}

/// Parses `/proc/meminfo` contents into host [`MemoryInfo`] in exact bytes.
pub fn parse_proc_meminfo(content: &str) -> Result<MemoryInfo, PlatformError> {
    let mut mem_total: Option<u64> = None;
    let mut mem_available: Option<u64> = None;
    let mut mem_free: Option<u64> = None;
    let mut buffers: Option<u64> = None;
    let mut cached: Option<u64> = None;

    for line in content.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let mut tokens = rest.split_whitespace();
        let Some(val_str) = tokens.next() else {
            continue;
        };
        let Ok(raw_val) = val_str.parse::<u64>() else {
            continue;
        };
        let bytes = match tokens.next() {
            None | Some("kB") | Some("KB") => raw_val.saturating_mul(1024),
            Some("B") => raw_val,
            Some("mB") | Some("MB") => raw_val.saturating_mul(1024 * 1024),
            Some(_) => raw_val.saturating_mul(1024),
        };

        match key.trim() {
            "MemTotal" => mem_total = Some(bytes),
            "MemAvailable" => mem_available = Some(bytes),
            "MemFree" => mem_free = Some(bytes),
            "Buffers" => buffers = Some(bytes),
            "Cached" => cached = Some(bytes),
            _ => {}
        }
    }

    let total_phys_bytes = mem_total.filter(|&v| v > 0).ok_or_else(|| {
        PlatformError::ProbeFailed("Missing or zero MemTotal in /proc/meminfo".to_owned())
    })?;

    let avail_phys_bytes = mem_available
        .unwrap_or_else(|| {
            mem_free
                .unwrap_or(0)
                .saturating_add(buffers.unwrap_or(0))
                .saturating_add(cached.unwrap_or(0))
        })
        .min(total_phys_bytes);

    Ok(MemoryInfo {
        total_phys_bytes,
        avail_phys_bytes,
    })
}

/// Probes CPU topology, hybrid P/E-core split, cgroup CPU quota, and L3 cache on `/`.
pub fn probe_topology() -> Result<LinuxTopology, PlatformError> {
    let affinity = current_thread_affinity_cpus();
    probe_topology_at(Path::new("/"), affinity.as_deref())
}

/// Probes CPU topology under a custom `root` and optional `sched_getaffinity` CPU allow-list.
pub fn probe_topology_at(
    root: &Path,
    affinity_mask: Option<&[u32]>,
) -> Result<LinuxTopology, PlatformError> {
    let cpuinfo_raw = fs::read_to_string(root.join("proc/cpuinfo")).ok();
    let allowed_cpus = resolve_allowed_cpus(root, cpuinfo_raw.as_deref(), affinity_mask);

    let core_primaries =
        resolve_physical_core_primaries(root, &allowed_cpus, cpuinfo_raw.as_deref());
    let mut physical_cores = (core_primaries.len() as u32).max(1);
    let mut logical_threads = (allowed_cpus.len() as u32).max(physical_cores);

    let (mut p_cores, mut e_cores, mut p_core_affinities) =
        classify_hybrid_cores(root, &core_primaries);

    if let Some(cg_raw) = fs::read_to_string(root.join("proc/self/cgroup"))
        .ok()
        .as_deref()
    {
        let cg = parse_proc_self_cgroup(cg_raw);
        if let Some(quota_cpus) = probe_cgroup_cpu_quota(root, &cg) {
            logical_threads = logical_threads.min(quota_cpus).max(1);
            physical_cores = physical_cores.min(logical_threads).max(1);
            if p_cores > 0 || e_cores == 0 {
                p_cores = p_cores.min(physical_cores).max(1);
            } else {
                p_cores = 0;
            }
            e_cores = physical_cores.saturating_sub(p_cores);
            p_core_affinities.truncate(p_cores as usize);
        }
    }

    let l3_cache_bytes = probe_l3_cache_bytes_at(root, &allowed_cpus);

    Ok(LinuxTopology {
        physical_cores,
        p_cores,
        e_cores,
        logical_threads,
        l3_cache_bytes,
        p_core_affinities,
    })
}

/// Returns ordered primary logical CPU IDs for physical P-cores on the live system.
pub fn probe_p_core_affinities() -> Result<Vec<usize>, PlatformError> {
    Ok(probe_topology()?.p_core_affinities)
}

/// Probes complete [`CpuInfo`] on the live system (`/`).
pub fn probe_cpu_info() -> Result<CpuInfo, PlatformError> {
    let affinity = current_thread_affinity_cpus();
    probe_cpu_info_at(Path::new("/"), affinity.as_deref())
}

/// Probes complete [`CpuInfo`] under a custom `root` and optional `sched_getaffinity` mask.
pub fn probe_cpu_info_at(
    root: &Path,
    affinity_mask: Option<&[u32]>,
) -> Result<CpuInfo, PlatformError> {
    let topo = probe_topology_at(root, affinity_mask)?;
    let mut brand = probe_cpu_brand_string();
    if brand == "Unknown CPU"
        && let Some(cpuinfo_raw) = fs::read_to_string(root.join("proc/cpuinfo"))
            .ok()
            .as_deref()
        && let Some(fallback_brand) = parse_proc_cpuinfo_brand(cpuinfo_raw)
    {
        brand = fallback_brand;
    }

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

#[derive(Debug, Default)]
struct ParsedCgroupPaths {
    v2_path: Option<String>,
    v1_memory_path: Option<String>,
    v1_cpu_path: Option<String>,
}

fn parse_proc_self_cgroup(content: &str) -> ParsedCgroupPaths {
    let mut parsed = ParsedCgroupPaths::default();
    for line in content.lines() {
        let mut cols = line.splitn(3, ':');
        let Some(hierarchy_id) = cols.next().map(str::trim) else {
            continue;
        };
        let Some(controllers) = cols.next().map(str::trim) else {
            continue;
        };
        let Some(rel_path) = cols.next().map(str::trim) else {
            continue;
        };

        if hierarchy_id == "0" && controllers.is_empty() {
            parsed.v2_path = Some(rel_path.to_owned());
        } else {
            if controllers.split(',').any(|c| c == "memory") {
                parsed.v1_memory_path = Some(rel_path.to_owned());
            }
            if controllers.split(',').any(|c| c == "cpu") {
                parsed.v1_cpu_path = Some(rel_path.to_owned());
            }
        }
    }
    parsed
}

/// Safely joins a `/proc/self/cgroup` relative path onto `base`, stripping leading `/` and
/// rejecting any `..` or Windows prefix components so `base` can never be escaped.
fn safe_cgroup_join(base: &Path, rel: &str) -> Option<PathBuf> {
    let mut out = base.to_path_buf();
    for comp in Path::new(rel.trim()).components() {
        match comp {
            Component::Normal(seg) => out.push(seg),
            Component::RootDir | Component::CurDir => {}
            Component::ParentDir | Component::Prefix(_) => return None,
        }
    }
    Some(out)
}

fn collect_cgroup_ancestors(cg_root: &Path, rel: &str) -> Option<(PathBuf, Vec<PathBuf>)> {
    let leaf = safe_cgroup_join(cg_root, rel)?;
    let mut dirs = Vec::new();
    let mut cur = leaf.as_path();
    loop {
        dirs.push(cur.to_path_buf());
        if cur == cg_root {
            break;
        }
        match cur.parent() {
            Some(parent) if parent.starts_with(cg_root) => cur = parent,
            _ => break,
        }
    }
    Some((leaf, dirs))
}

fn read_u64_file(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn parse_stat_key(content: &str, key: &str) -> Option<u64> {
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(k) = parts.next() else {
            continue;
        };
        let Some(v) = parts.next() else {
            continue;
        };
        if k == key
            && let Ok(parsed) = v.parse::<u64>()
        {
            return Some(parsed);
        }
    }
    None
}

fn apply_cgroup_memory_limits(
    root: &Path,
    host: MemoryInfo,
    cg: &ParsedCgroupPaths,
) -> Option<MemoryInfo> {
    let cg_v2_root = root.join("sys/fs/cgroup");
    if let Some(ref v2_rel) = cg.v2_path
        && cg_v2_root.join("cgroup.controllers").is_file()
    {
        let (leaf_dir, ancestors) = collect_cgroup_ancestors(&cg_v2_root, v2_rel)?;
        let mut min_limit: Option<u64> = None;
        let mut min_avail: Option<u64> = None;
        for dir in ancestors {
            let Ok(raw_max) = fs::read_to_string(dir.join("memory.max")) else {
                continue;
            };
            let trimmed = raw_max.trim();
            if trimmed == "max" {
                continue;
            }
            let Ok(limit) = trimmed.parse::<u64>() else {
                continue;
            };
            if limit >= host.total_phys_bytes {
                continue;
            }
            min_limit = Some(min_limit.map_or(limit, |b| b.min(limit)));
            let current = read_u64_file(&dir.join("memory.current"))
                .or_else(|| read_u64_file(&leaf_dir.join("memory.current")))
                .unwrap_or(0);
            let stat_raw = fs::read_to_string(dir.join("memory.stat"))
                .ok()
                .or_else(|| fs::read_to_string(leaf_dir.join("memory.stat")).ok());
            let inactive_file = stat_raw
                .as_deref()
                .and_then(|s| parse_stat_key(s, "inactive_file"))
                .unwrap_or(0);
            let cg_used = current.saturating_sub(inactive_file);
            let headroom = limit.saturating_sub(cg_used);
            min_avail = Some(min_avail.map_or(headroom, |b| b.min(headroom)));
        }

        if let Some(cg_limit) = min_limit {
            let total_phys_bytes = host.total_phys_bytes.min(cg_limit);
            let avail_phys_bytes = host
                .avail_phys_bytes
                .min(min_avail.unwrap_or(total_phys_bytes))
                .min(total_phys_bytes);
            return Some(MemoryInfo {
                total_phys_bytes,
                avail_phys_bytes,
            });
        }
        return None;
    }

    if let Some(ref v1_rel) = cg.v1_memory_path {
        let cg_v1_mem_root = root.join("sys/fs/cgroup/memory");
        let (leaf_dir, ancestors) = collect_cgroup_ancestors(&cg_v1_mem_root, v1_rel)?;
        let mut min_limit: Option<u64> = None;
        let mut min_avail: Option<u64> = None;
        for dir in ancestors {
            let Some(limit) = read_u64_file(&dir.join("memory.limit_in_bytes")) else {
                continue;
            };
            if limit >= host.total_phys_bytes || limit >= CGROUP_V1_UNLIMITED_SENTINEL {
                continue;
            }
            min_limit = Some(min_limit.map_or(limit, |b| b.min(limit)));
            let usage = read_u64_file(&dir.join("memory.usage_in_bytes"))
                .or_else(|| read_u64_file(&leaf_dir.join("memory.usage_in_bytes")))
                .unwrap_or(0);
            let stat_raw = fs::read_to_string(dir.join("memory.stat"))
                .ok()
                .or_else(|| fs::read_to_string(leaf_dir.join("memory.stat")).ok());
            let inactive_file = stat_raw
                .as_deref()
                .and_then(|s| {
                    parse_stat_key(s, "total_inactive_file")
                        .or_else(|| parse_stat_key(s, "inactive_file"))
                })
                .unwrap_or(0);
            let cg_used = usage.saturating_sub(inactive_file);
            let headroom = limit.saturating_sub(cg_used);
            min_avail = Some(min_avail.map_or(headroom, |b| b.min(headroom)));
        }

        if let Some(cg_limit) = min_limit {
            let total_phys_bytes = host.total_phys_bytes.min(cg_limit);
            let avail_phys_bytes = host
                .avail_phys_bytes
                .min(min_avail.unwrap_or(total_phys_bytes))
                .min(total_phys_bytes);
            return Some(MemoryInfo {
                total_phys_bytes,
                avail_phys_bytes,
            });
        }
    }

    None
}

fn probe_cgroup_cpu_quota(root: &Path, cg: &ParsedCgroupPaths) -> Option<u32> {
    let cg_v2_root = root.join("sys/fs/cgroup");
    if let Some(ref v2_rel) = cg.v2_path
        && cg_v2_root.join("cgroup.controllers").is_file()
    {
        let (_, ancestors) = collect_cgroup_ancestors(&cg_v2_root, v2_rel)?;
        let mut tightest: Option<u32> = None;
        for dir in ancestors {
            let Ok(raw) = fs::read_to_string(dir.join("cpu.max")) else {
                continue;
            };
            let mut parts = raw.split_whitespace();
            let Some(quota_str) = parts.next() else {
                continue;
            };
            if quota_str == "max" {
                continue;
            }
            let Some(period_str) = parts.next() else {
                continue;
            };
            let (Ok(quota), Ok(period)) = (quota_str.parse::<u64>(), period_str.parse::<u64>())
            else {
                continue;
            };
            if quota == 0 || period == 0 {
                continue;
            }
            let cpus = ((quota as f64) / (period as f64)).ceil().max(1.0) as u32;
            tightest = Some(tightest.map_or(cpus, |b| b.min(cpus)));
        }
        return tightest;
    }

    if let Some(ref v1_rel) = cg.v1_cpu_path {
        let candidates = [
            root.join("sys/fs/cgroup/cpu,cpuacct"),
            root.join("sys/fs/cgroup/cpuacct,cpu"),
            root.join("sys/fs/cgroup/cpu"),
        ];
        let cg_v1_cpu_root = candidates.into_iter().find(|p| p.is_dir())?;
        let (_, ancestors) = collect_cgroup_ancestors(&cg_v1_cpu_root, v1_rel)?;
        let mut tightest: Option<u32> = None;
        for dir in ancestors {
            let Ok(raw_quota) = fs::read_to_string(dir.join("cpu.cfs_quota_us")) else {
                continue;
            };
            let Ok(quota) = raw_quota.trim().parse::<i64>() else {
                continue;
            };
            if quota <= 0 {
                continue;
            }
            let Some(period) = read_u64_file(&dir.join("cpu.cfs_period_us")) else {
                continue;
            };
            if period == 0 {
                continue;
            }
            let cpus = ((quota as f64) / (period as f64)).ceil().max(1.0) as u32;
            tightest = Some(tightest.map_or(cpus, |b| b.min(cpus)));
        }
        return tightest;
    }

    None
}

/// Parses a Linux sysfs CPU list (e.g., `"0-3,8-11"`, `"0"`, `"0-7\n"`) into sorted unique CPU IDs.
#[must_use]
pub fn parse_cpulist(raw: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for token in raw.trim().split(',') {
        let part = token.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((start_s, end_s)) = part.split_once('-') {
            if let (Ok(start), Ok(end)) =
                (start_s.trim().parse::<u32>(), end_s.trim().parse::<u32>())
                && start <= end
                && end - start <= MAX_CPULIST_RANGE_SPAN
            {
                out.extend(start..=end);
            }
        } else if let Ok(single) = part.parse::<u32>() {
            out.push(single);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Parses a Linux sysfs hex CPU bitmask (`shared_cpu_map`, e.g., `"00000001,000000ff"`) into
/// sorted unique CPU IDs.
#[must_use]
pub fn parse_cpumap(raw: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for (word_idx, hex_word) in raw.trim().split(',').rev().enumerate() {
        let trimmed = hex_word.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(word) = u32::from_str_radix(trimmed.trim_start_matches("0x"), 16) else {
            continue;
        };
        let base = (word_idx as u32).saturating_mul(32);
        for bit in 0..32u32 {
            if (word & (1u32 << bit)) != 0 {
                out.push(base.saturating_add(bit));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn parse_proc_cpuinfo_processors(content: &str) -> Vec<u32> {
    let mut out = Vec::new();
    for line in content.lines() {
        let Some((key, val)) = line.split_once(':') else {
            continue;
        };
        if key.trim() == "processor"
            && let Ok(id) = val.trim().parse::<u32>()
        {
            out.push(id);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn parse_proc_cpuinfo_brand(content: &str) -> Option<String> {
    for target_key in ["model name", "Model", "Hardware"] {
        for line in content.lines() {
            let Some((key, val)) = line.split_once(':') else {
                continue;
            };
            if key.trim() == target_key {
                let cleaned: String = val.split_whitespace().collect::<Vec<_>>().join(" ");
                if !cleaned.is_empty() {
                    return Some(cleaned);
                }
            }
        }
    }
    None
}

fn resolve_allowed_cpus(
    root: &Path,
    cpuinfo_raw: Option<&str>,
    affinity_mask: Option<&[u32]>,
) -> Vec<u32> {
    let mut online = fs::read_to_string(root.join("sys/devices/system/cpu/online"))
        .ok()
        .map(|s| parse_cpulist(&s))
        .unwrap_or_default();

    if online.is_empty()
        && let Some(raw) = cpuinfo_raw
    {
        online = parse_proc_cpuinfo_processors(raw);
    }

    if online.is_empty() {
        let n = std::thread::available_parallelism()
            .map(|p| p.get() as u32)
            .unwrap_or(1)
            .max(1);
        online = (0..n).collect();
    }

    if let Some(mask) = affinity_mask
        && !mask.is_empty()
    {
        let mask_set: HashSet<u32> = mask.iter().copied().collect();
        let filtered: Vec<u32> = online
            .iter()
            .copied()
            .filter(|id| mask_set.contains(id))
            .collect();
        if !filtered.is_empty() {
            return filtered;
        }
        let mut fallback = mask.to_vec();
        fallback.sort_unstable();
        fallback.dedup();
        return fallback;
    }

    online
}

fn resolve_physical_core_primaries(
    root: &Path,
    allowed_cpus: &[u32],
    cpuinfo_raw: Option<&str>,
) -> Vec<u32> {
    let allowed_set: HashSet<u32> = allowed_cpus.iter().copied().collect();
    let mut seen_groups: HashSet<Vec<u32>> = HashSet::new();
    let mut primaries = Vec::new();
    let mut incomplete = false;
    let cpu_base = root.join("sys/devices/system/cpu");

    for &cpu_id in allowed_cpus {
        let topo_dir = cpu_base.join(format!("cpu{cpu_id}/topology"));
        let siblings_raw = fs::read_to_string(topo_dir.join("thread_siblings_list"))
            .or_else(|_| fs::read_to_string(topo_dir.join("core_cpus_list")))
            .ok();
        let Some(raw) = siblings_raw else {
            incomplete = true;
            continue;
        };
        let mut group: Vec<u32> = parse_cpulist(&raw)
            .into_iter()
            .filter(|id| allowed_set.contains(id))
            .collect();
        if group.is_empty() {
            incomplete = true;
            continue;
        }
        group.sort_unstable();
        group.dedup();
        if seen_groups.insert(group.clone()) {
            primaries.push(group[0]);
        }
    }

    if !incomplete && !primaries.is_empty() {
        primaries.sort_unstable();
        return primaries;
    }

    // Fallback: parse `(physical id, core id)` pairs from `/proc/cpuinfo`.
    if let Some(raw) = cpuinfo_raw {
        let mut pairs: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut cur_proc: Option<u32> = None;
        let mut cur_phys: Option<u32> = None;
        let mut cur_core: Option<u32> = None;
        let mut saw_pair_fields = false;

        let flush_block = |proc_id: Option<u32>,
                           phys_id: Option<u32>,
                           core_id: Option<u32>,
                           pairs: &mut BTreeMap<(u32, u32), u32>,
                           saw_pair: &mut bool| {
            if let (Some(p), Some(phys), Some(core)) = (proc_id, phys_id, core_id)
                && allowed_set.contains(&p)
            {
                *saw_pair = true;
                pairs
                    .entry((phys, core))
                    .and_modify(|e| *e = (*e).min(p))
                    .or_insert(p);
            }
        };

        for line in raw.lines() {
            if line.trim().is_empty() {
                flush_block(
                    cur_proc.take(),
                    cur_phys.take(),
                    cur_core.take(),
                    &mut pairs,
                    &mut saw_pair_fields,
                );
                continue;
            }
            let Some((key, val)) = line.split_once(':') else {
                continue;
            };
            let v = val.trim();
            match key.trim() {
                "processor" => cur_proc = v.parse::<u32>().ok(),
                "physical id" => cur_phys = v.parse::<u32>().ok(),
                "core id" => cur_core = v.parse::<u32>().ok(),
                _ => {}
            }
        }
        flush_block(
            cur_proc,
            cur_phys,
            cur_core,
            &mut pairs,
            &mut saw_pair_fields,
        );

        if saw_pair_fields && !pairs.is_empty() {
            let mut from_cpuinfo: Vec<u32> = pairs.into_values().collect();
            from_cpuinfo.sort_unstable();
            return from_cpuinfo;
        }
    }

    // Final fallback: 1 physical core per allowed logical CPU.
    allowed_cpus.to_vec()
}

fn classify_hybrid_cores(root: &Path, core_primaries: &[u32]) -> (u32, u32, Vec<usize>) {
    let p_list = fs::read_to_string(root.join("sys/devices/cpu_core/cpus"))
        .ok()
        .map(|s| parse_cpulist(&s))
        .unwrap_or_default();
    let e_list = fs::read_to_string(root.join("sys/devices/cpu_atom/cpus"))
        .ok()
        .map(|s| parse_cpulist(&s))
        .unwrap_or_default();
    let lp_list = fs::read_to_string(root.join("sys/devices/cpu_lowpower/cpus"))
        .ok()
        .map(|s| parse_cpulist(&s))
        .unwrap_or_default();

    let physical_cores = (core_primaries.len() as u32).max(1);
    if !p_list.is_empty() && (!e_list.is_empty() || !lp_list.is_empty()) {
        let p_set: HashSet<u32> = p_list.into_iter().collect();
        let p_affinities: Vec<usize> = core_primaries
            .iter()
            .copied()
            .filter(|id| p_set.contains(id))
            .map(|id| id as usize)
            .collect();
        let p_cores = p_affinities.len() as u32;
        let e_cores = physical_cores.saturating_sub(p_cores);
        (p_cores, e_cores, p_affinities)
    } else {
        let p_affinities: Vec<usize> = core_primaries
            .iter()
            .copied()
            .map(|id| id as usize)
            .collect();
        (physical_cores, 0, p_affinities)
    }
}

/// Parses Linux sysfs cache size strings such as `"32768K"`, `"32M"`, `"1G"`, or `"33554432"`.
#[must_use]
pub fn parse_cache_size_bytes(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let last = s.as_bytes()[s.len() - 1];
    if last.is_ascii_alphabetic() {
        let num_str = s[..s.len() - 1].trim();
        let base = num_str.parse::<u64>().ok()?;
        let mult = match last.to_ascii_uppercase() {
            b'K' => 1024u64,
            b'M' => 1024u64 * 1024,
            b'G' => 1024u64 * 1024 * 1024,
            _ => return None,
        };
        Some(base.saturating_mul(mult))
    } else {
        s.parse::<u64>().ok()
    }
}

/// Sums unique L3 cache slices visible to `allowed_cpus` under `root`, returning `0` safely
/// when sysfs cache entries are absent or unreadable.
#[must_use]
pub fn probe_l3_cache_bytes_at(root: &Path, allowed_cpus: &[u32]) -> u64 {
    let cpu_base = root.join("sys/devices/system/cpu");
    let mut seen_slices: HashSet<Vec<u32>> = HashSet::new();
    let mut total_l3_bytes = 0u64;

    for &cpu_id in allowed_cpus {
        let cache_dir = cpu_base.join(format!("cpu{cpu_id}/cache"));
        let Ok(entries) = fs::read_dir(&cache_dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("index") {
                continue;
            }
            let idx_path = entry.path();
            let Ok(level_raw) = fs::read_to_string(idx_path.join("level")) else {
                continue;
            };
            if level_raw.trim() != "3" {
                continue;
            }
            let Ok(type_raw) = fs::read_to_string(idx_path.join("type")) else {
                continue;
            };
            let cache_type = type_raw.trim();
            if !cache_type.eq_ignore_ascii_case("unified")
                && !cache_type.eq_ignore_ascii_case("data")
            {
                continue;
            }
            let Some(size_bytes) = fs::read_to_string(idx_path.join("size"))
                .ok()
                .and_then(|s| parse_cache_size_bytes(&s))
                .filter(|&v| v > 0)
            else {
                continue;
            };

            let shared_cpus = fs::read_to_string(idx_path.join("shared_cpu_list"))
                .ok()
                .map(|s| parse_cpulist(&s))
                .filter(|v| !v.is_empty())
                .or_else(|| {
                    fs::read_to_string(idx_path.join("shared_cpu_map"))
                        .ok()
                        .map(|s| parse_cpumap(&s))
                        .filter(|v| !v.is_empty())
                });

            let Some(mut slice_key) = shared_cpus else {
                continue;
            };
            slice_key.sort_unstable();
            slice_key.dedup();
            if seen_slices.insert(slice_key) {
                total_l3_bytes = total_l3_bytes.saturating_add(size_bytes);
            }
        }
    }

    total_l3_bytes
}
