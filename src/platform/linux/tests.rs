use crate::platform::linux::cpu_ram::{
    parse_cache_size_bytes, parse_cpulist, parse_cpumap, parse_proc_meminfo, probe_cpu_info_at,
    probe_l3_cache_bytes_at, probe_memory_info_at, probe_topology_at,
};
use crate::platform::{CpuInfo, PlatformError};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

static NEXT_TEMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = NEXT_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "which_model_ai_linux_test_{prefix}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test root");
        Self { path: dir }
    }

    fn root(&self) -> &Path {
        &self.path
    }

    fn write(&self, rel: &str, content: &str) {
        let full = self.path.join(rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create temp parent dirs");
        }
        fs::write(&full, content).expect("write temp test fixture");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn setup_basic_smp_sysfs(tmp: &TempDir, online: &str, pairs: &[(u32, &str)]) {
    tmp.write("sys/devices/system/cpu/online", online);
    for &(cpu_id, siblings) in pairs {
        tmp.write(
            &format!("sys/devices/system/cpu/cpu{cpu_id}/topology/thread_siblings_list"),
            siblings,
        );
    }
}

#[test]
fn proc_meminfo_parses_memavailable_fallback_and_errors() {
    let with_avail = "\
MemTotal:       16384000 kB
MemFree:         2048000 kB
MemAvailable:   10240000 kB
Buffers:          512000 kB
Cached:          4096000 kB
";
    let mem = parse_proc_meminfo(with_avail).expect("parse meminfo with MemAvailable");
    assert_eq!(mem.total_phys_bytes, 16_384_000 * KIB);
    assert_eq!(mem.avail_phys_bytes, 10_240_000 * KIB);

    // Without MemAvailable, falls back to MemFree + Buffers + Cached (clamped to MemTotal).
    let without_avail = "\
MemTotal:        8388608 kB
MemFree:         1048576 kB
Buffers:          262144 kB
Cached:          2097152 kB
";
    let fallback = parse_proc_meminfo(without_avail).expect("parse meminfo without MemAvailable");
    assert_eq!(fallback.total_phys_bytes, 8_388_608 * KIB);
    assert_eq!(
        fallback.avail_phys_bytes,
        (1_048_576 + 262_144 + 2_097_152) * KIB
    );

    // Fallback sum exceeding MemTotal is clamped cleanly.
    let clamped = "\
MemTotal:        1000 kB
MemFree:          600 kB
Buffers:          300 kB
Cached:           400 kB
";
    let clamped_mem = parse_proc_meminfo(clamped).expect("clamped meminfo");
    assert_eq!(clamped_mem.total_phys_bytes, 1000 * KIB);
    assert_eq!(clamped_mem.avail_phys_bytes, 1000 * KIB);

    // Missing or zero MemTotal returns ProbeFailed.
    let missing_total = "MemFree: 1024 kB\n";
    assert!(matches!(
        parse_proc_meminfo(missing_total),
        Err(PlatformError::ProbeFailed(_))
    ));
    let zero_total = "MemTotal: 0 kB\nMemAvailable: 0 kB\n";
    assert!(matches!(
        parse_proc_meminfo(zero_total),
        Err(PlatformError::ProbeFailed(_))
    ));
}

#[test]
fn cgroup_v2_memory_limits_handle_max_hierarchy_and_path_safety() {
    let host_meminfo = "\
MemTotal:       33554432 kB
MemAvailable:   25165824 kB
";
    // 1. memory.max = "max" leaves host RAM untouched.
    let tmp_max = TempDir::new("cg2_max");
    tmp_max.write("proc/meminfo", host_meminfo);
    tmp_max.write("proc/self/cgroup", "0::/user.slice/test\n");
    tmp_max.write("sys/fs/cgroup/cgroup.controllers", "cpu memory\n");
    tmp_max.write("sys/fs/cgroup/memory.max", "max\n");
    tmp_max.write("sys/fs/cgroup/user.slice/test/memory.max", "max\n");
    let mem_unlimited = probe_memory_info_at(tmp_max.root()).expect("cg2 max probe");
    assert_eq!(mem_unlimited.total_phys_bytes, 32 * GIB);
    assert_eq!(mem_unlimited.avail_phys_bytes, 24 * GIB);

    // 2. Numeric leaf limit + tighter parent limit: reads memory.current & inactive_file from
    //    the limiting ancestor (`user.slice`) so sibling container usage is accounted for.
    let tmp_hier = TempDir::new("cg2_hier");
    tmp_hier.write("proc/meminfo", host_meminfo);
    tmp_hier.write("proc/self/cgroup", "0::/user.slice/test\n");
    tmp_hier.write("sys/fs/cgroup/cgroup.controllers", "cpu memory\n");
    // Parent limit = 8 GiB, leaf limit = 16 GiB -> parent (8 GiB) is tighter.
    tmp_hier.write(
        "sys/fs/cgroup/user.slice/memory.max",
        &format!("{}\n", 8 * GIB),
    );
    tmp_hier.write(
        "sys/fs/cgroup/user.slice/memory.current",
        &format!("{}\n", 3 * GIB),
    );
    tmp_hier.write(
        "sys/fs/cgroup/user.slice/memory.stat",
        &format!("anon {}\ninactive_file {}\n", 2 * GIB, GIB),
    );
    tmp_hier.write(
        "sys/fs/cgroup/user.slice/test/memory.max",
        &format!("{}\n", 16 * GIB),
    );
    tmp_hier.write(
        "sys/fs/cgroup/user.slice/test/memory.current",
        &format!("{}\n", 512 * MIB),
    );
    tmp_hier.write(
        "sys/fs/cgroup/user.slice/test/memory.stat",
        "inactive_file 0\n",
    );

    let mem_hier = probe_memory_info_at(tmp_hier.root()).expect("cg2 hierarchical probe");
    // cg_used = 3 GiB - 1 GiB = 2 GiB -> avail = min(24 GiB, 8 GiB - 2 GiB) = 6 GiB.
    assert_eq!(mem_hier.total_phys_bytes, 8 * GIB);
    assert_eq!(mem_hier.avail_phys_bytes, 6 * GIB);

    // 3. Path traversal `..` in /proc/self/cgroup is rejected safely without escaping temp root.
    let tmp_escape = TempDir::new("cg2_escape");
    tmp_escape.write("proc/meminfo", host_meminfo);
    tmp_escape.write("proc/self/cgroup", "0::/user.slice/../../escape\n");
    tmp_escape.write("sys/fs/cgroup/cgroup.controllers", "cpu memory\n");
    tmp_escape.write("sys/fs/cgroup/memory.max", &format!("{}\n", 4 * GIB));
    let mem_escape = probe_memory_info_at(tmp_escape.root()).expect("cg2 path safety");
    assert_eq!(mem_escape.total_phys_bytes, 32 * GIB);
    assert_eq!(mem_escape.avail_phys_bytes, 24 * GIB);
}

#[test]
fn cgroup_v1_memory_limits_handle_comma_controllers_sentinel_and_total_inactive_file() {
    let host_meminfo = "\
MemTotal:       16777216 kB
MemAvailable:   12582912 kB
";
    // 1. i64::MAX PAGE_SIZE-aligned sentinel (9223372036854771712) is treated as unlimited.
    let tmp_sentinel = TempDir::new("cg1_sentinel");
    tmp_sentinel.write("proc/meminfo", host_meminfo);
    tmp_sentinel.write(
        "proc/self/cgroup",
        "4:cpu,cpuacct:/docker/abc\n8:blkio,memory:/docker/abc\n",
    );
    tmp_sentinel.write(
        "sys/fs/cgroup/memory/docker/abc/memory.limit_in_bytes",
        "9223372036854771712\n",
    );
    let mem_unlim = probe_memory_info_at(tmp_sentinel.root()).expect("cg1 sentinel");
    assert_eq!(mem_unlim.total_phys_bytes, 16 * GIB);
    assert_eq!(mem_unlim.avail_phys_bytes, 12 * GIB);

    // 2. Finite limit with comma-separated `cpuacct,memory` and `total_inactive_file` preferred
    //    over `inactive_file`.
    let tmp_finite = TempDir::new("cg1_finite");
    tmp_finite.write("proc/meminfo", host_meminfo);
    tmp_finite.write(
        "proc/self/cgroup",
        "5:cpuacct,memory:/kubepods/pod123\n2:cpuset:/kubepods/pod123\n",
    );
    tmp_finite.write(
        "sys/fs/cgroup/memory/kubepods/pod123/memory.limit_in_bytes",
        &format!("{}\n", 6 * GIB),
    );
    tmp_finite.write(
        "sys/fs/cgroup/memory/kubepods/pod123/memory.usage_in_bytes",
        &format!("{}\n", 3 * GIB),
    );
    tmp_finite.write(
        "sys/fs/cgroup/memory/kubepods/pod123/memory.stat",
        &format!("inactive_file {}\ntotal_inactive_file {}\n", 256 * MIB, GIB),
    );
    let mem_finite = probe_memory_info_at(tmp_finite.root()).expect("cg1 finite");
    // cg_used = 3 GiB - 1 GiB (total_inactive_file) = 2 GiB -> avail = 6 GiB - 2 GiB = 4 GiB.
    assert_eq!(mem_finite.total_phys_bytes, 6 * GIB);
    assert_eq!(mem_finite.avail_phys_bytes, 4 * GIB);
}

#[test]
fn cgroup_v2_and_v1_cpu_quotas_clamp_topology_cleanly() {
    // 8 physical cores / 16 threads in sysfs.
    let pairs: Vec<(u32, String)> = (0..8).map(|c| (c, format!("{c},{}", c + 8))).collect();
    let pairs_ref: Vec<(u32, &str)> = pairs
        .iter()
        .map(|(c, s)| (*c, s.as_str()))
        .chain((8..16).map(|c| (c, pairs[(c - 8) as usize].1.as_str())))
        .collect();

    // 1. cgroup v2 cpu.max = "200000 100000" -> 2 CPUs.
    let tmp_v2 = TempDir::new("cg2_cpu");
    setup_basic_smp_sysfs(&tmp_v2, "0-15\n", &pairs_ref);
    tmp_v2.write("proc/self/cgroup", "0::/container.slice\n");
    tmp_v2.write("sys/fs/cgroup/cgroup.controllers", "cpu memory\n");
    tmp_v2.write("sys/fs/cgroup/container.slice/cpu.max", "200000 100000\n");
    let topo_v2 = probe_topology_at(tmp_v2.root(), None).expect("cg2 cpu quota");
    assert_eq!(topo_v2.logical_threads, 2);
    assert_eq!(topo_v2.physical_cores, 2);
    assert_eq!(topo_v2.p_cores, 2);
    assert_eq!(topo_v2.e_cores, 0);
    assert_eq!(topo_v2.p_core_affinities.len(), 2);

    // 2. cgroup v2 cpu.max = "max 100000" -> unclamped (8P/16T).
    let tmp_v2_max = TempDir::new("cg2_cpu_max");
    setup_basic_smp_sysfs(&tmp_v2_max, "0-15\n", &pairs_ref);
    tmp_v2_max.write("proc/self/cgroup", "0::/container.slice\n");
    tmp_v2_max.write("sys/fs/cgroup/cgroup.controllers", "cpu memory\n");
    tmp_v2_max.write("sys/fs/cgroup/container.slice/cpu.max", "max 100000\n");
    let topo_v2_max = probe_topology_at(tmp_v2_max.root(), None).expect("cg2 cpu max");
    assert_eq!(topo_v2_max.logical_threads, 16);
    assert_eq!(topo_v2_max.physical_cores, 8);
    assert_eq!(topo_v2_max.p_cores, 8);

    // 3. cgroup v1 cpu,cpuacct quota = 300000 / period = 100000 -> 3 CPUs.
    let tmp_v1 = TempDir::new("cg1_cpu");
    setup_basic_smp_sysfs(&tmp_v1, "0-15\n", &pairs_ref);
    tmp_v1.write("proc/self/cgroup", "3:cpu,cpuacct:/kubepods/p1\n");
    tmp_v1.write(
        "sys/fs/cgroup/cpu,cpuacct/kubepods/p1/cpu.cfs_quota_us",
        "300000\n",
    );
    tmp_v1.write(
        "sys/fs/cgroup/cpu,cpuacct/kubepods/p1/cpu.cfs_period_us",
        "100000\n",
    );
    let topo_v1 = probe_topology_at(tmp_v1.root(), None).expect("cg1 cpu quota");
    assert_eq!(topo_v1.logical_threads, 3);
    assert_eq!(topo_v1.physical_cores, 3);
    assert_eq!(topo_v1.p_cores, 3);
    assert_eq!(topo_v1.p_core_affinities.len(), 3);
}

#[test]
fn sysfs_topology_handles_smt_hybrid_ecore_only_and_fallbacks() {
    // 1. Hybrid CPU: 4 P-cores (SMT threads 0-7: pairs 0-1, 2-3, 4-5, 6-7) + 4 E-cores (8-11).
    let tmp_hybrid = TempDir::new("hybrid");
    tmp_hybrid.write("sys/devices/system/cpu/online", "0-11\n");
    for (c0, c1) in [(0, 1), (2, 3), (4, 5), (6, 7)] {
        let s = format!("{c0},{c1}\n");
        tmp_hybrid.write(
            &format!("sys/devices/system/cpu/cpu{c0}/topology/thread_siblings_list"),
            &s,
        );
        tmp_hybrid.write(
            &format!("sys/devices/system/cpu/cpu{c1}/topology/thread_siblings_list"),
            &s,
        );
    }
    for e in 8..12 {
        tmp_hybrid.write(
            &format!("sys/devices/system/cpu/cpu{e}/topology/thread_siblings_list"),
            &format!("{e}\n"),
        );
    }
    tmp_hybrid.write("sys/devices/cpu_core/cpus", "0-7\n");
    tmp_hybrid.write("sys/devices/cpu_atom/cpus", "8-11\n");

    let full_hybrid = probe_topology_at(tmp_hybrid.root(), None).expect("hybrid full");
    assert_eq!(full_hybrid.physical_cores, 8);
    assert_eq!(full_hybrid.p_cores, 4);
    assert_eq!(full_hybrid.e_cores, 4);
    assert_eq!(full_hybrid.logical_threads, 12);
    assert_eq!(full_hybrid.p_core_affinities, vec![0, 2, 4, 6]);

    // 2. E-core-only taskset (`affinity_mask` = 8..=11): p_cores == 0, e_cores == 4,
    //    and CpuInfo::preferred_bench_threads() falls back cleanly to physical_cores (4).
    let e_only_mask = [8u32, 9, 10, 11];
    let e_only_topo =
        probe_topology_at(tmp_hybrid.root(), Some(&e_only_mask)).expect("hybrid e-only");
    assert_eq!(e_only_topo.physical_cores, 4);
    assert_eq!(e_only_topo.p_cores, 0);
    assert_eq!(e_only_topo.e_cores, 4);
    assert_eq!(e_only_topo.logical_threads, 4);
    assert!(e_only_topo.p_core_affinities.is_empty());

    let e_only_cpu = CpuInfo {
        brand: "Hybrid Test".to_owned(),
        physical_cores: e_only_topo.physical_cores,
        p_cores: e_only_topo.p_cores,
        e_cores: e_only_topo.e_cores,
        logical_threads: e_only_topo.logical_threads,
        l3_cache_bytes: 0,
        has_avx2: true,
        has_fma: true,
        has_avx512: false,
        has_vnni: false,
        has_neon: false,
    };
    assert_eq!(e_only_cpu.preferred_bench_threads(), 4);

    // E-core-only taskset combined with cgroup v2 quota preserves p_cores == 0!
    tmp_hybrid.write("proc/self/cgroup", "0::/ecore.slice\n");
    tmp_hybrid.write("sys/fs/cgroup/cgroup.controllers", "cpu\n");
    tmp_hybrid.write("sys/fs/cgroup/ecore.slice/cpu.max", "200000 100000\n");
    let e_only_quota =
        probe_topology_at(tmp_hybrid.root(), Some(&e_only_mask)).expect("e-only + quota");
    assert_eq!(e_only_quota.logical_threads, 2);
    assert_eq!(e_only_quota.physical_cores, 2);
    assert_eq!(e_only_quota.p_cores, 0);
    assert_eq!(e_only_quota.e_cores, 2);

    // 3. Missing sysfs `topology/` falls back to /proc/cpuinfo `(physical id, core id)`.
    let tmp_cpuinfo = TempDir::new("cpuinfo_fallback");
    tmp_cpuinfo.write("sys/devices/system/cpu/online", "0-3\n");
    tmp_cpuinfo.write(
        "proc/cpuinfo",
        "\
processor\t: 0
model name\t: Fallback Test CPU
physical id\t: 0
core id\t\t: 0

processor\t: 1
model name\t: Fallback Test CPU
physical id\t: 0
core id\t\t: 1

processor\t: 2
model name\t: Fallback Test CPU
physical id\t: 0
core id\t\t: 0

processor\t: 3
model name\t: Fallback Test CPU
physical id\t: 0
core id\t\t: 1
",
    );
    let topo_cpuinfo = probe_topology_at(tmp_cpuinfo.root(), None).expect("cpuinfo fallback");
    assert_eq!(topo_cpuinfo.physical_cores, 2);
    assert_eq!(topo_cpuinfo.logical_threads, 4);
    assert_eq!(topo_cpuinfo.p_cores, 2);
    assert_eq!(topo_cpuinfo.p_core_affinities, vec![0, 1]);

    // 4. Missing both sysfs `topology/` and `(physical id, core id)` falls back 1-to-1.
    let tmp_minimal = TempDir::new("minimal_fallback");
    tmp_minimal.write("sys/devices/system/cpu/online", "0-2\n");
    tmp_minimal.write(
        "proc/cpuinfo",
        "processor\t: 0\nprocessor\t: 1\nprocessor\t: 2\n",
    );
    let topo_min = probe_topology_at(tmp_minimal.root(), None).expect("1-to-1 fallback");
    assert_eq!(topo_min.physical_cores, 3);
    assert_eq!(topo_min.logical_threads, 3);
    assert_eq!(topo_min.p_cores, 3);
    assert_eq!(topo_min.l3_cache_bytes, 0);

    // Also verify probe_cpu_info_at completes cleanly without panicking.
    let cpu_info = probe_cpu_info_at(tmp_minimal.root(), None).expect("probe_cpu_info_at");
    assert_eq!(cpu_info.physical_cores, 3);
    assert_eq!(cpu_info.l3_cache_bytes, 0);
}

#[test]
fn l3_cache_deduplicates_ccds_supports_map_fallback_and_returns_zero_when_missing() {
    // 1. Two CCDs: CPUs 0-3 share 32 MiB Unified L3; CPUs 4-7 share 32 MiB Data (mixed case) L3.
    //    Instruction L1/L2 and non-L3 entries are ignored; slice without list or map is skipped.
    let tmp = TempDir::new("l3_ccd");
    for cpu in 0..8u32 {
        // L1 Instruction (ignored)
        tmp.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index0/level"),
            "1\n",
        );
        tmp.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index0/type"),
            "Instruction\n",
        );
        tmp.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index0/size"),
            "32K\n",
        );
        tmp.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index0/shared_cpu_list"),
            &format!("{cpu}\n"),
        );

        // L3 slice
        tmp.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index3/level"),
            "3\n",
        );
        if cpu < 4 {
            tmp.write(
                &format!("sys/devices/system/cpu/cpu{cpu}/cache/index3/type"),
                "Unified\n",
            );
            tmp.write(
                &format!("sys/devices/system/cpu/cpu{cpu}/cache/index3/size"),
                "32768K\n",
            );
            tmp.write(
                &format!("sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"),
                "0-3\n",
            );
        } else {
            // Second CCD uses lowercase "data", MiB suffix, and hex `shared_cpu_map` fallback!
            tmp.write(
                &format!("sys/devices/system/cpu/cpu{cpu}/cache/index3/type"),
                "data\n",
            );
            tmp.write(
                &format!("sys/devices/system/cpu/cpu{cpu}/cache/index3/size"),
                "32M\n",
            );
            tmp.write(
                &format!("sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_map"),
                "000000f0\n",
            );
        }

        // Malformed L3 slice lacking both `shared_cpu_list` and `shared_cpu_map` must be skipped.
        tmp.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index4/level"),
            "3\n",
        );
        tmp.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index4/type"),
            "Unified\n",
        );
        tmp.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index4/size"),
            "16M\n",
        );
    }

    let allowed: Vec<u32> = (0..8).collect();
    let total_l3 = probe_l3_cache_bytes_at(tmp.root(), &allowed);
    assert_eq!(total_l3, 64 * MIB);

    // 2. Completely missing cache/ directory safely returns 0 without panicking.
    let tmp_missing = TempDir::new("l3_missing");
    assert_eq!(
        probe_l3_cache_bytes_at(tmp_missing.root(), &[0, 1, 2, 3]),
        0
    );

    // 3. Direct parser edge-case checks for cpulist, cpumap, and cache size units.
    assert_eq!(parse_cpulist("0-3, 8-9, 8, \n"), vec![0, 1, 2, 3, 8, 9]);
    assert!(parse_cpulist("").is_empty());
    assert!(parse_cpulist("5-2").is_empty());
    assert_eq!(parse_cpumap("00000001,0000000f"), vec![0, 1, 2, 3, 32]);
    assert_eq!(parse_cpumap("0x0a"), vec![1, 3]);
    assert_eq!(parse_cache_size_bytes("32768K"), Some(32 * MIB));
    assert_eq!(parse_cache_size_bytes("64M"), Some(64 * MIB));
    assert_eq!(parse_cache_size_bytes("1G"), Some(GIB));
    assert_eq!(parse_cache_size_bytes("4096"), Some(4096));
    assert_eq!(parse_cache_size_bytes(""), None);
}

#[cfg(target_os = "linux")]
#[test]
fn linux_live_platform_probe_invariants() {
    use crate::platform::HardwareProbe;
    use crate::platform::linux::LinuxPlatform;

    let plat = LinuxPlatform::new();
    let hw = plat.probe_system().expect("live Linux probe_system");

    assert!(!hw.cpu.brand.is_empty());
    assert!(hw.cpu.physical_cores >= 1);
    assert!(hw.cpu.logical_threads >= hw.cpu.physical_cores);
    assert_eq!(hw.cpu.p_cores + hw.cpu.e_cores, hw.cpu.physical_cores);
    // Container/VM hosts may legitimately lack sysfs L3 entries (`0` fallback).
    let _l3_non_negative: u64 = hw.cpu.l3_cache_bytes;

    assert!(hw.memory.total_phys_bytes > 0);
    assert!(hw.memory.avail_phys_bytes > 0);
    assert!(hw.memory.avail_phys_bytes <= hw.memory.total_phys_bytes);

    let gpus = plat
        .probe_gpus()
        .expect("live Linux probe_gpus does not panic");
    for gpu in &gpus {
        assert!(!gpu.name.is_empty());
    }
}

#[cfg(all(target_os = "linux", feature = "gpu"))]
#[test]
fn linux_sysfs_gpu_mem_parses_amdgpu_fields_and_rejects_empty_bus_id() {
    use crate::platform::linux::vulkan::read_sysfs_gpu_mem;

    let tmp = TempDir::new("sysfs_gpu_mem");
    tmp.write(
        "sys/bus/pci/devices/0000:03:00.0/mem_info_vram_total",
        "17163091968\n",
    );
    tmp.write(
        "sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used",
        "536870912\n",
    );
    tmp.write(
        "sys/bus/pci/devices/0000:03:00.0/mem_info_gtt_total",
        "8589934592\n",
    );

    let parsed = read_sysfs_gpu_mem("0000:03:00.0", tmp.root()).expect("sysfs gpu mem");
    assert_eq!(parsed.vram_total, Some(17_163_091_968));
    assert_eq!(parsed.vram_used, Some(536_870_912));
    assert_eq!(parsed.gtt_total, Some(8_589_934_592));

    assert!(read_sysfs_gpu_mem("", tmp.root()).is_none());
    assert!(read_sysfs_gpu_mem("0000:99:00.0", tmp.root()).is_none());
}

#[test]
fn adversarial_proc_and_sysfs_inputs_never_panic_and_handle_over_64_cpus() {
    // 1. Empty /proc/meminfo returns ProbeFailed without panic.
    assert!(matches!(
        parse_proc_meminfo(""),
        Err(PlatformError::ProbeFailed(_))
    ));

    // 2. Empty /proc/self/cgroup, empty sysfs online, empty cache, and malformed quota/period
    //    (negative quota `-1`, `0` period) do not panic or clamp to 0 cores.
    let tmp_adv = TempDir::new("adv_quota_empty");
    tmp_adv.write(
        "proc/meminfo",
        "MemTotal:       8388608 kB\nMemAvailable:   4194304 kB\n",
    );
    tmp_adv.write("proc/self/cgroup", "");
    tmp_adv.write("sys/devices/system/cpu/online", "");
    tmp_adv.write("proc/cpuinfo", "processor : 0\nmodel name :   \n");
    let mem_empty_cg = probe_memory_info_at(tmp_adv.root()).expect("empty cgroup meminfo");
    assert_eq!(mem_empty_cg.total_phys_bytes, 8 * GIB);
    assert_eq!(mem_empty_cg.avail_phys_bytes, 4 * GIB);

    let topo_empty = probe_topology_at(tmp_adv.root(), None).expect("empty sysfs online");
    assert!(topo_empty.physical_cores >= 1);
    assert_eq!(topo_empty.l3_cache_bytes, 0);

    // cgroup v2 `0` period (`100000 0`) and cgroup v1 negative quota (`-1`) / `0` period are ignored.
    tmp_adv.write("proc/self/cgroup", "0::/bad.slice\n");
    tmp_adv.write("sys/fs/cgroup/cgroup.controllers", "cpu memory\n");
    tmp_adv.write("sys/fs/cgroup/bad.slice/cpu.max", "100000 0\n");
    tmp_adv.write("sys/devices/system/cpu/online", "0-3\n");
    let topo_zero_period_v2 = probe_topology_at(tmp_adv.root(), None).expect("v2 zero period");
    assert_eq!(topo_zero_period_v2.logical_threads, 4);

    let tmp_v1_neg = TempDir::new("adv_v1_neg");
    tmp_v1_neg.write("sys/devices/system/cpu/online", "0-3\n");
    tmp_v1_neg.write("proc/self/cgroup", "2:cpu:/bad\n");
    tmp_v1_neg.write("sys/fs/cgroup/cpu/bad/cpu.cfs_quota_us", "-1\n");
    tmp_v1_neg.write("sys/fs/cgroup/cpu/bad/cpu.cfs_period_us", "0\n");
    let topo_v1_neg = probe_topology_at(tmp_v1_neg.root(), None).expect("v1 neg quota");
    assert_eq!(topo_v1_neg.logical_threads, 4);

    // 3. Malformed hex bitmasks and >64 CPUs in shared_cpu_map and parse_cpulist.
    assert!(parse_cpumap("").is_empty());
    assert!(parse_cpumap("0x").is_empty());
    assert!(parse_cpumap("0000000100000000").is_empty()); // >32-bit word safely skipped
    assert_eq!(parse_cpumap("zzzz,0000000f"), vec![0, 1, 2, 3]);
    assert_eq!(
        parse_cpumap("0000000f,00000000,00000000,00000001"),
        vec![0, 96, 97, 98, 99]
    );
    assert_eq!(parse_cpulist("0-127").len(), 128);
    assert!(parse_cpulist("0-4294967295").is_empty()); // bounded span guard

    // 4. >64 CPUs L3 cache deduplication via shared_cpu_map across two sockets (CPUs 0..64, 64..128).
    let tmp_128 = TempDir::new("adv_128_l3");
    let low_mask = "00000000,00000000,ffffffff,ffffffff\n";
    let high_mask = "ffffffff,ffffffff,00000000,00000000\n";
    for cpu in [0u32, 63, 64, 127] {
        tmp_128.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index3/level"),
            "3\n",
        );
        tmp_128.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index3/type"),
            "Unified\n",
        );
        tmp_128.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index3/size"),
            "64M\n",
        );
        tmp_128.write(
            &format!("sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_map"),
            if cpu < 64 { low_mask } else { high_mask },
        );
    }
    assert_eq!(
        probe_l3_cache_bytes_at(tmp_128.root(), &[0, 63, 64, 127]),
        128 * MIB
    );

    // 5. Non-ASCII / whitespace-normalized /proc/cpuinfo brand never panics.
    let tmp_brand = TempDir::new("adv_brand");
    tmp_brand.write("sys/devices/system/cpu/online", "0\n");
    tmp_brand.write(
        "proc/cpuinfo",
        "processor\t: 0\nmodel name\t:   Test\u{00AE}  CPU   \n",
    );
    let info = probe_cpu_info_at(tmp_brand.root(), None).expect("non-ASCII cpuinfo probe");
    assert!(!info.brand.is_empty());

    // 6. Nested cgroup v2: parent (8 GiB limit, 7.9 GiB used -> 0.1 GiB free) constrains tighter
    //    child (4 GiB limit, 3.5 GiB used -> 0.5 GiB free).
    let tmp_nested = TempDir::new("adv_nested_cgv2");
    tmp_nested.write(
        "proc/meminfo",
        "MemTotal:       33554432 kB\nMemAvailable:   30000000 kB\n",
    );
    tmp_nested.write("proc/self/cgroup", "0::/parent/child\n");
    tmp_nested.write("sys/fs/cgroup/cgroup.controllers", "memory cpu\n");
    tmp_nested.write("sys/fs/cgroup/memory.max", "max\n");
    tmp_nested.write("sys/fs/cgroup/parent/memory.max", &format!("{}\n", 8 * GIB));
    tmp_nested.write(
        "sys/fs/cgroup/parent/memory.current",
        &format!("{}\n", (79 * GIB) / 10),
    );
    tmp_nested.write(
        "sys/fs/cgroup/parent/child/memory.max",
        &format!("{}\n", 4 * GIB),
    );
    tmp_nested.write(
        "sys/fs/cgroup/parent/child/memory.current",
        &format!("{}\n", (35 * GIB) / 10),
    );
    let mem_nested = probe_memory_info_at(tmp_nested.root()).expect("nested cgroup v2 mem");
    assert_eq!(mem_nested.total_phys_bytes, 4 * GIB);
    assert_eq!(mem_nested.avail_phys_bytes, 8 * GIB - (79 * GIB) / 10);

    // 7. Partial sysfs topology (cpu0 readable, cpu1 missing) falls back cleanly without dropping cpu1.
    let tmp_partial = TempDir::new("adv_partial_sysfs");
    tmp_partial.write("sys/devices/system/cpu/online", "0-1\n");
    tmp_partial.write(
        "sys/devices/system/cpu/cpu0/topology/thread_siblings_list",
        "0\n",
    );
    tmp_partial.write(
        "proc/cpuinfo",
        "processor\t: 0\nphysical id\t: 0\ncore id\t: 0\n\nprocessor\t: 1\nphysical id\t: 0\ncore id\t: 1\n",
    );
    let partial_info = probe_cpu_info_at(tmp_partial.root(), None).expect("partial sysfs fallback");
    assert_eq!(partial_info.physical_cores, 2);

    // 8. Hybrid cpu_core + cpu_lowpower (without cpu_atom) still distinguishes P-cores vs E/LP-E cores.
    let tmp_lp = TempDir::new("adv_lowpower");
    tmp_lp.write("sys/devices/system/cpu/online", "0-3\n");
    for c in 0..4u32 {
        tmp_lp.write(
            &format!("sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"),
            &format!("{c}\n"),
        );
    }
    tmp_lp.write("sys/devices/cpu_core/cpus", "0-1\n");
    tmp_lp.write("sys/devices/cpu_lowpower/cpus", "2-3\n");
    let lp_info = probe_cpu_info_at(tmp_lp.root(), None).expect("lowpower hybrid probe");
    assert_eq!((lp_info.p_cores, lp_info.e_cores), (2, 2));
}
