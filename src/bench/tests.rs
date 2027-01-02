//! Unit tests for STREAM buffer sizing & L3-bypass bounds, SIMD numerical equivalence
//! (AVX2/AVX-512 == scalar), `tau` clamping, Vulkan/DX12 adapter matching, and native Windows invariants.

use crate::bench::cpu_compute::{
    SimdDispatch, compute_thermal_tau, fp32_fma_dispatch, fp32_fma_scalar, int8_q4_dot_dispatch,
    int8_q4_dot_scalar, make_fp32_tiles, make_int8_q4_tiles, run_compute_benchmark,
};
use crate::bench::cpu_stream::{
    STREAM_MAX_WORKING_SET_BYTES, STREAM_MIN_WORKING_SET_BYTES, aggregate_pass_wall_secs,
    compute_stream_sizing, run_stream_with_elements, stream_read_only_scalar,
    stream_read_only_slice, stream_triad_scalar, stream_triad_slice,
};
use crate::engine::roofline::{TAU_MAX, TAU_MIN};
use crate::platform::{BenchMode, CpuBenchConfig};
use std::time::{Duration, Instant};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn stream_sizing_bypasses_l3_and_respects_anti_swap_caps_and_floor() {
    // Ryzen 3 5300U (4 MiB L3, 5 GiB avail): 32 MiB/array -> 96 MiB total (8x L3 per array!)
    let p_5300u = compute_stream_sizing(4 * MIB, 5 * GIB, 32 * MIB, 4);
    assert_eq!(p_5300u.bytes_per_array, 32 * MIB);
    assert_eq!(p_5300u.total_working_set_bytes, 96 * MIB);
    assert!(p_5300u.bypasses_l3_per_array);
    assert_eq!(p_5300u.elements_per_array % (512 * 4), 0);

    // Ryzen 5 5600X (32 MiB L3, 12 GiB avail): 4 * 32 MiB = 128 MiB/array -> ~384 MiB total.
    // Rounding UP to 4 KiB page-aligned chunk (`512 * 6` f64s) preserves `bypasses_l3_per_array`.
    let p_5600x = compute_stream_sizing(32 * MIB, 12 * GIB, 32 * MIB, 6);
    assert!(p_5600x.total_working_set_bytes <= STREAM_MAX_WORKING_SET_BYTES);
    assert!(p_5600x.bytes_per_array >= 128 * MIB);
    assert!(p_5600x.bypasses_l3_per_array);
    assert_eq!(p_5600x.elements_per_array % (512 * 6), 0);

    // Single-CCD 3D V-Cache (96 MiB X3D, 32 GiB avail): bypasses 4 * L3 = 384 MiB/array (~1152 MiB total).
    let p_x3d = compute_stream_sizing(96 * MIB, 32 * GIB, 32 * MIB, 8);
    assert!(p_x3d.total_working_set_bytes <= STREAM_MAX_WORKING_SET_BYTES);
    assert!(p_x3d.bytes_per_array >= 384 * MIB);
    assert!(p_x3d.bypasses_l3_per_array);

    // Dual-CCD 3D V-Cache (128 MiB X3D, 32 GiB avail): bypasses 4 * L3 = 512 MiB/array (~1536 MiB total).
    let p_dual_x3d = compute_stream_sizing(128 * MIB, 32 * GIB, 32 * MIB, 16);
    assert!(p_dual_x3d.total_working_set_bytes <= STREAM_MAX_WORKING_SET_BYTES);
    assert!(p_dual_x3d.bytes_per_array >= 512 * MIB);
    assert!(p_dual_x3d.bypasses_l3_per_array);

    // 96 MiB X3D with low 2 GiB free RAM: capped at <= 512 MiB (25% avail_phys), flags false honestly!
    let p_x3d_low = compute_stream_sizing(96 * MIB, 2 * GIB, 32 * MIB, 8);
    assert!(p_x3d_low.total_working_set_bytes <= 512 * MIB);
    assert!(!p_x3d_low.bypasses_l3_per_array);

    // Extreme server L3 (768 MiB EPYC, 64 GiB avail): capped at <= 2048 MiB, flags false honestly!
    let p_epyc = compute_stream_sizing(768 * MIB, 64 * GIB, 32 * MIB, 64);
    assert!(p_epyc.total_working_set_bytes <= STREAM_MAX_WORKING_SET_BYTES);
    assert!(!p_epyc.bypasses_l3_per_array);

    // Low available RAM (400 MiB avail, 32 MiB L3): strictly capped at <= 25% of avail_phys (100 MiB)
    let p_low_ram = compute_stream_sizing(32 * MIB, 400 * MIB, 32 * MIB, 4);
    assert!(p_low_ram.total_working_set_bytes <= 100 * MIB);
    assert!(p_low_ram.total_working_set_bytes >= STREAM_MIN_WORKING_SET_BYTES);

    // Extreme zero/tiny RAM: enforces >= 16 MiB floor cleanly without panic or 0-length buffer
    let p_zero = compute_stream_sizing(4 * MIB, 0, 32 * MIB, 4);
    assert!(p_zero.elements_per_array > 0);
    assert!(p_zero.total_working_set_bytes <= STREAM_MIN_WORKING_SET_BYTES);
    assert!(p_zero.total_working_set_bytes >= 15 * MIB);

    // High synthetic thread counts (512 and 100_000) never drop well below 16 MiB or exceed cap
    let p_512 = compute_stream_sizing(4 * MIB, 0, 32 * MIB, 512);
    assert!(p_512.total_working_set_bytes <= STREAM_MIN_WORKING_SET_BYTES);
    assert!(p_512.total_working_set_bytes >= 15 * MIB);

    let p_huge_t = compute_stream_sizing(4 * MIB, 0, 32 * MIB, 100_000);
    assert!(p_huge_t.elements_per_array > 0);
    assert!(p_huge_t.total_working_set_bytes <= STREAM_MIN_WORKING_SET_BYTES);
}

#[test]
fn stream_simd_kernels_match_scalar_reference() {
    // Exercise all 8-byte alignment offsets (0..8, covering every offset mod 32 & 64 for the
    // `vmovntpd` prologue) across short boundary lengths AND a long unaligned-tail slice.
    let lengths = [0usize, 1, 3, 15, 16, 17, 31, 1031];
    let sentinel = -999.25_f64;

    for &len in &lengths {
        for offset in 0..8usize {
            let total = offset + len + 4;
            let b_buf: Vec<f64> = (0..total).map(|i| 1.25 + (i as f64) * 0.125).collect();
            let c_buf: Vec<f64> = (0..total).map(|i| -0.5 + (i as f64) * 0.0625).collect();
            let mut a_simd_buf = vec![sentinel; total];
            let mut a_scalar_buf = vec![sentinel; total];

            let b = &b_buf[offset..offset + len];
            let c = &c_buf[offset..offset + len];
            stream_triad_slice(&mut a_simd_buf[offset..offset + len], b, c, 3.0);
            stream_triad_scalar(&mut a_scalar_buf[offset..offset + len], b, c, 3.0);

            // Sentinel guards before and after the slice must be untouched (zero OOB writes).
            for &val in &a_simd_buf[..offset] {
                assert_eq!(
                    val, sentinel,
                    "leading sentinel clobbered (len={len}, off={offset})"
                );
            }
            for &val in &a_simd_buf[(offset + len)..total] {
                assert_eq!(
                    val, sentinel,
                    "trailing sentinel clobbered (len={len}, off={offset})"
                );
            }

            let a_simd = &a_simd_buf[offset..offset + len];
            let a_scalar = &a_scalar_buf[offset..offset + len];
            for i in 0..len {
                let diff = (a_simd[i] - a_scalar[i]).abs();
                assert!(
                    diff <= 1e-12,
                    "triad mismatch (len={len}, off={offset}) at {i}: simd={} vs scalar={}",
                    a_simd[i],
                    a_scalar[i]
                );
            }

            let r_simd = stream_read_only_slice(a_simd, b, c);
            let r_scalar = stream_read_only_scalar(a_scalar, b, c);
            let rel = (r_simd - r_scalar).abs() / r_scalar.abs().max(1.0);
            assert!(
                rel <= 1e-12,
                "read_only mismatch (len={len}, off={offset}): simd={r_simd} vs scalar={r_scalar}"
            );
        }
    }
}

#[test]
fn aggregate_pass_wall_secs_eliminates_barrier_wake_skew() {
    let base = Instant::now();
    // Thread 0 wakes 1.1 ms late and finishes at 3.6 ms (local span = 2.5 ms);
    // Thread 1 wakes at 0.0 ms and finishes at 3.5 ms (true wall span = 3.6 ms!).
    let spans = vec![
        vec![(
            base + Duration::from_micros(1_100),
            base + Duration::from_micros(3_600),
        )],
        vec![(base, base + Duration::from_micros(3_500))],
    ];
    let dts = aggregate_pass_wall_secs(&spans);
    assert_eq!(dts.len(), 1);
    assert!(
        (dts[0] - 0.0036).abs() < 1e-9,
        "expected 3.6 ms wall span, got {}",
        dts[0]
    );
}

#[test]
fn simd_fp32_fma_and_int8_q4_dot_match_scalar_reference() {
    let (decay, bias) = make_fp32_tiles();
    let dispatch = SimdDispatch::detect();

    // FP32 FMA: SIMD and scalar must agree closely and stay cleanly bounded near ~128.0 (zero NaN/Inf/denormal)
    let scalar_f32 = fp32_fma_scalar(&decay, &bias, 64);
    let simd_f32 = fp32_fma_dispatch(dispatch, &decay, &bias, 64);
    assert!(scalar_f32.is_finite() && simd_f32.is_finite());
    assert!((120.0..=140.0).contains(&simd_f32));
    let rel_err = (simd_f32 - scalar_f32).abs() / scalar_f32.abs().max(1.0);
    assert!(
        rel_err <= 1e-4,
        "FP32 FMA mismatch ({dispatch:?}): simd={simd_f32} vs scalar={scalar_f32} (rel={rel_err})"
    );

    // Q4/INT8 dot-product: ZERO saturation -> BIT-EXACT integer equality!
    let (weights, acts) = make_int8_q4_tiles();
    let scalar_i64 = int8_q4_dot_scalar(&weights, &acts, 17);
    let simd_i64 = int8_q4_dot_dispatch(dispatch, &weights, &acts, 17);
    assert_eq!(
        simd_i64, scalar_i64,
        "INT8 Q4-dot mismatch ({dispatch:?}): simd={simd_i64} vs scalar={scalar_i64}"
    );
}

#[test]
fn thermal_tau_clamping_covers_all_bounds() {
    assert_eq!(compute_thermal_tau(200.0, 200.0), TAU_MAX);
    assert_eq!(compute_thermal_tau(200.0, 240.0), TAU_MAX); // noise > 1.0 clamped
    assert_eq!(compute_thermal_tau(200.0, 150.0), 0.75);
    assert_eq!(compute_thermal_tau(200.0, 10.0), TAU_MIN); // < 0.25 clamped
    assert_eq!(compute_thermal_tau(0.0, 100.0), TAU_MIN);
    assert_eq!(compute_thermal_tau(f64::NAN, 100.0), TAU_MIN);
    assert_eq!(compute_thermal_tau(200.0, f64::INFINITY), TAU_MIN);
}

#[test]
fn fast_synthetic_stream_and_compute_smoke_test() {
    let stream = run_stream_with_elements(65_536, 2, 2, &|_| {}).expect("small STREAM run");
    assert!(stream.triad_gb_s.is_finite() && stream.triad_gb_s > 0.0);
    assert!(stream.read_only_gb_s.is_finite() && stream.read_only_gb_s > 0.0);
    assert_eq!(stream.working_set_bytes, 3 * 65_536 * 8);

    let mut fast_cfg = CpuBenchConfig::for_mode(BenchMode::Quick);
    fast_cfg.warmup_ms = 0;
    fast_cfg.sustained_ms = 0;
    fast_cfg.compute_target_ms = 25;
    let comp = run_compute_benchmark(2, &fast_cfg, &|_| {}).expect("fast compute smoke");
    assert!(comp.fp32_burst_gflops.is_finite() && comp.fp32_burst_gflops > 0.0);
    assert!(comp.int8_burst_gops.is_finite() && comp.int8_burst_gops > 0.0);
    assert!((TAU_MIN..=TAU_MAX).contains(&comp.thermal_tau));
}

#[cfg(target_os = "windows")]
#[test]
fn win32_hardware_probe_invariants() {
    use crate::platform::HardwareProbe;
    use crate::platform::windows::{WindowsPlatform, cpu_ram};

    let plat = WindowsPlatform::new();
    let hw = plat.probe_system().expect("Win32 probe_system succeeds");

    assert!(!hw.cpu.brand.is_empty());
    assert_ne!(hw.cpu.brand, "Unknown CPU");
    assert!(hw.cpu.physical_cores >= 1);
    assert!(hw.cpu.p_cores >= 1);
    assert_eq!(hw.cpu.p_cores + hw.cpu.e_cores, hw.cpu.physical_cores);
    assert!(hw.cpu.logical_threads >= hw.cpu.physical_cores);
    assert!(hw.cpu.l3_cache_bytes > 0);

    assert!(hw.memory.total_phys_bytes > 0);
    assert!(hw.memory.avail_phys_bytes > 0);
    assert!(hw.memory.avail_phys_bytes <= hw.memory.total_phys_bytes);

    let p_affs = cpu_ram::probe_p_core_affinities().expect("P-core affinities");
    assert_eq!(p_affs.len(), hw.cpu.p_cores as usize);
    for aff in p_affs {
        assert_eq!(aff.mask.count_ones(), 1);
    }
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_bandwidth_buffer_sizing_enforces_cache_bust_caps_uma_safety_and_floor() {
    use crate::bench::gpu_wgpu::{
        GPU_BW_MAX_BUFFER_BYTES, GPU_BW_MIN_BUFFER_BYTES, compute_gpu_bandwidth_buffer_bytes,
    };
    use crate::platform::GpuMemoryArchitecture;

    // RTX 4090 (22.8 GiB budget, 2 GiB binding, Discrete): hits exact 192 MiB target (busts 72 MiB L2)
    let rtx4090 = compute_gpu_bandwidth_buffer_bytes(
        192 * MIB,
        22 * GIB,
        2 * GIB,
        4 * GIB,
        GpuMemoryArchitecture::Discrete,
        Some(48 * GIB),
    )
    .expect("RTX 4090 sizing");
    assert_eq!(rtx4090, 192 * MIB);

    // Oversized 512 MiB target strictly clamped <= 256 MiB
    let capped_256 = compute_gpu_bandwidth_buffer_bytes(
        512 * MIB,
        22 * GIB,
        2 * GIB,
        4 * GIB,
        GpuMemoryArchitecture::Discrete,
        None,
    )
    .expect("256 MiB cap");
    assert_eq!(capped_256, GPU_BW_MAX_BUFFER_BYTES);

    // Adapter binding limit (e.g., 128 MiB) strictly respected
    let binding_capped = compute_gpu_bandwidth_buffer_bytes(
        192 * MIB,
        12 * GIB,
        128 * MIB,
        4 * GIB,
        GpuMemoryArchitecture::Discrete,
        None,
    )
    .expect("binding cap");
    assert_eq!(binding_capped, 128 * MIB);

    // 25% of LOCAL.Budget cap (e.g., 256 MiB usable VRAM -> 64 MiB single buffer)
    let vram_quarter = compute_gpu_bandwidth_buffer_bytes(
        192 * MIB,
        256 * MIB,
        2 * GIB,
        4 * GIB,
        GpuMemoryArchitecture::Discrete,
        None,
    )
    .expect("25% budget cap");
    assert_eq!(vram_quarter, 64 * MIB);

    // UMA under healthy free RAM (5 GiB free, 5.4 GiB budget): hits 192 MiB cleanly
    let uma_healthy = compute_gpu_bandwidth_buffer_bytes(
        192 * MIB,
        5_400 * MIB,
        2 * GIB,
        4 * GIB,
        GpuMemoryArchitecture::UnifiedUma,
        Some(5 * GIB),
    )
    .expect("UMA healthy sizing");
    assert_eq!(uma_healthy, 192 * MIB);

    // UMA under tight free RAM (1.2 GiB free): clamped to <= avail/12 (~102 MiB) so 3x buffers stay <= 25% free RAM
    let uma_tight = compute_gpu_bandwidth_buffer_bytes(
        192 * MIB,
        5_400 * MIB,
        2 * GIB,
        4 * GIB,
        GpuMemoryArchitecture::UnifiedUma,
        Some(1_200 * MIB),
    )
    .expect("UMA tight RAM sizing");
    assert_eq!(uma_tight, 100 * MIB);
    assert!(uma_tight >= GPU_BW_MIN_BUFFER_BYTES);

    // UMA under severe low-RAM pressure (64 MiB free): never exceeds avail_phys / 4 (16 MiB)
    let uma_low_ram = compute_gpu_bandwidth_buffer_bytes(
        192 * MIB,
        5_400 * MIB,
        2 * GIB,
        4 * GIB,
        GpuMemoryArchitecture::UnifiedUma,
        Some(64 * MIB),
    )
    .expect("UMA 64 MiB low-RAM sizing");
    assert_eq!(uma_low_ram, 16 * MIB);
    assert!(uma_low_ram <= 64 * MIB / 4);

    // 16 MiB floor respected when 80 MiB budget gives 20 MiB quarter and target is tiny
    let floored = compute_gpu_bandwidth_buffer_bytes(
        4 * MIB,
        80 * MIB,
        2 * GIB,
        4 * GIB,
        GpuMemoryArchitecture::UnifiedUma,
        Some(2 * GIB),
    )
    .expect("16 MiB floor");
    assert_eq!(floored, GPU_BW_MIN_BUFFER_BYTES);

    // Degenerate tiny limits (< 4 MiB) fail cleanly without panic
    assert!(
        compute_gpu_bandwidth_buffer_bytes(
            192 * MIB,
            8 * MIB,
            2 * GIB,
            4 * GIB,
            GpuMemoryArchitecture::Discrete,
            None,
        )
        .is_err()
    );
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_tdr_chunk_sizing_stays_strictly_below_50ms_across_gpu_range() {
    use crate::bench::gpu_wgpu::{
        GPU_TDR_MAX_TARGET_CHUNK_MS, compute_bandwidth_dispatches_per_submit,
        compute_tdr_safe_iters,
    };

    // Vega 6 (~1 TFLOPS): 8 iters in 0.55 ms -> target 35 ms -> ~509 iters (predicted ~35 ms < 50 ms)
    let vega_iters = compute_tdr_safe_iters(8, 0.55, 35);
    assert!((480..=540).contains(&vega_iters));

    // RTX 4090 (~80 TFLOPS): 65536 iters in 42 ms -> target 35 ms -> ~54,613 iters (< 50 ms)
    let rtx_iters = compute_tdr_safe_iters(65_536, 42.0, 35);
    assert!((53_000..=56_000).contains(&rtx_iters));

    // Absurdly large target (5000 ms > 2000 ms WDDM TDR!) strictly clamped to <= 45 ms (< 50 ms)
    let clamped_iters = compute_tdr_safe_iters(100, 10.0, 5_000);
    let expected_max = ((100.0 * (GPU_TDR_MAX_TARGET_CHUNK_MS as f64 / 10.0)).round()) as u32;
    assert_eq!(clamped_iters, expected_max);

    // Degenerate pilot durations never panic or overflow
    assert_eq!(compute_tdr_safe_iters(16, 0.0, 35), 16);
    assert_eq!(compute_tdr_safe_iters(16, f64::NAN, 35), 16);
    assert_eq!(compute_tdr_safe_iters(16, -5.0, 35), 16);

    // Bandwidth dispatch batching keeps fast GPUs around ~35 ms and slow GPUs at 1 dispatch
    assert_eq!(compute_bandwidth_dispatches_per_submit(0.8, 35), 32); // capped at 32 (~25.6 ms)
    assert_eq!(compute_bandwidth_dispatches_per_submit(17.5, 35), 2);
    assert_eq!(compute_bandwidth_dispatches_per_submit(60.0, 35), 1);
}

#[cfg(all(target_os = "windows", feature = "gpu"))]
#[test]
fn gpu_luid_matching_handles_hybrid_laptops_multi_gpu_and_rejects_warp() {
    use crate::bench::gpu_wgpu::{AdapterMatchCandidate, select_matching_adapter_index};
    use crate::platform::windows::dxgi::format_luid_id;
    use crate::platform::{GpuAdapterInfo, GpuComputeClass, GpuMemoryArchitecture, GpuVendor};

    let make_target =
        |luid: Option<(i32, u32)>, vendor: u32, dev: u32, name: &str| GpuAdapterInfo {
            id: luid
                .map(format_luid_id)
                .unwrap_or_else(|| "fallback:gpu".to_owned()),
            adapter_luid: luid,
            name: name.to_owned(),
            vendor: GpuVendor::from_pci_vendor_id(vendor),
            vendor_id: vendor,
            device_id: dev,
            memory_arch: GpuMemoryArchitecture::Discrete,
            compute_class: GpuComputeClass::NvidiaTensor,
            dedicated_vram_bytes: 8 * GIB,
            shared_system_memory_bytes: 8 * GIB,
            local_budget_bytes: 7 * GIB,
            local_current_usage_bytes: 0,
            non_local_budget_bytes: 8 * GIB,
            is_high_performance_preferred: true,
        };

    // Hybrid laptop + multi-GPU + WARP where `wgpu` order differs from DXGI HIGH_PERFORMANCE order
    let candidates = vec![
        AdapterMatchCandidate {
            luid: Some((0, 0x1001)),
            pci_bus_id: None,
            vendor_id: 0x8086,
            device_id: 0x46A6,
            name: "Intel(R) Iris(R) Xe Graphics".to_owned(),
            is_software_or_cpu: false,
        },
        AdapterMatchCandidate {
            luid: Some((0, 0x2001)),
            pci_bus_id: None,
            vendor_id: 0x10DE,
            device_id: 0x2684,
            name: "NVIDIA GeForce RTX 4090".to_owned(),
            is_software_or_cpu: false,
        },
        AdapterMatchCandidate {
            luid: Some((0, 0x2002)),
            pci_bus_id: None,
            vendor_id: 0x10DE,
            device_id: 0x2684,
            name: "NVIDIA GeForce RTX 4090".to_owned(),
            is_software_or_cpu: false,
        },
        AdapterMatchCandidate {
            luid: Some((0, 0x9999)),
            pci_bus_id: None,
            vendor_id: 0x1414,
            device_id: 0x008C,
            name: "Microsoft Basic Render Driver".to_owned(),
            is_software_or_cpu: true,
        },
    ];

    // Exact LUID distinguishes the second identical RTX 4090 cleanly
    let second_4090 = make_target(Some((0, 0x2002)), 0x10DE, 0x2684, "NVIDIA GeForce RTX 4090");
    assert_eq!(
        select_matching_adapter_index(&second_4090, &candidates),
        Some(2)
    );

    // A missing third identical RTX 4090 LUID MUST return None rather than cross-matching (0, 0x2001)
    let missing_4090 = make_target(Some((0, 0x2003)), 0x10DE, 0x2684, "NVIDIA GeForce RTX 4090");
    assert_eq!(
        select_matching_adapter_index(&missing_4090, &candidates),
        None
    );

    // Software/WARP candidate is strictly rejected even if target LUID matches it
    let warp_target = make_target(
        Some((0, 0x9999)),
        0x1414,
        0x008C,
        "Microsoft Basic Render Driver",
    );
    assert_eq!(
        select_matching_adapter_index(&warp_target, &candidates),
        None
    );

    // Fallback matching when LUID is absent matches by (vendor, device, name)
    let no_luid_igpu = make_target(None, 0x8086, 0x46A6, "Intel(R) Iris(R) Xe Graphics");
    assert_eq!(
        select_matching_adapter_index(&no_luid_igpu, &candidates),
        Some(0)
    );

    // PCIe transfer cap ordering: cap < 4 MiB never exceeds cap, and cap < 1 MiB returns Err
    use crate::bench::gpu_wgpu::compute_pcie_transfer_bytes;
    assert_eq!(
        compute_pcie_transfer_bytes(64 * MIB, 8 * GIB, 2 * GIB).unwrap(),
        64 * MIB
    );
    assert_eq!(
        compute_pcie_transfer_bytes(64 * MIB, 16 * MIB, 2 * GIB).unwrap(),
        2 * MIB
    );
    assert_eq!(
        compute_pcie_transfer_bytes(64 * MIB, 8 * GIB, 3 * MIB).unwrap(),
        3 * MIB
    );
    assert!(compute_pcie_transfer_bytes(64 * MIB, 4 * MIB, 2 * GIB).is_err());
    assert!(compute_pcie_transfer_bytes(64 * MIB, 8 * GIB, 512 * 1024).is_err());
}

#[cfg(all(target_os = "windows", feature = "gpu"))]
#[test]
fn win32_dxgi_probe_and_cpu_only_graceful_fallback_invariants() {
    use crate::bench::gpu_wgpu::benchmark_gpu_dx12;
    use crate::engine::lpr::{LprBaseline, evaluate_system_lpr};
    use crate::engine::roofline::{BackendKind, CalibrationConfig};
    use crate::platform::windows::WindowsPlatform;
    use crate::platform::windows::dxgi::{is_software_or_warp_adapter, parse_luid_id};
    use crate::platform::{
        CpuBenchmarkResult, GpuAdapterInfo, GpuBenchConfig, GpuComputeClass, GpuMemoryArchitecture,
        GpuVendor, HardwareProbe, SystemBenchmarkSnapshot,
    };

    let plat = WindowsPlatform::new();
    let hw = plat.probe_system().expect("Win32 + DXGI probe succeeds");

    // Every returned GPU must be genuine hardware (zero WARP/software adapters) with valid LUID
    for (idx, gpu) in hw.gpus.iter().enumerate() {
        assert!(!gpu.name.is_empty());
        assert!(!is_software_or_warp_adapter(
            0,
            gpu.vendor_id,
            gpu.device_id,
            &gpu.name
        ));
        assert!(gpu.adapter_luid.is_some());
        assert_eq!(parse_luid_id(&gpu.id), gpu.adapter_luid);

        let acc = hw.memory_accounting(Some(idx));
        if gpu.memory_arch == GpuMemoryArchitecture::UnifiedUma {
            assert_eq!(gpu.non_local_budget_bytes, 0);
            assert_eq!(
                acc.total_physical_pool_bytes,
                hw.memory
                    .total_phys_bytes
                    .saturating_add(gpu.dedicated_vram_bytes)
            );
            assert!(acc.gpu_usable_vram_bytes <= acc.combined_usable_bytes);
            assert_eq!(acc.wddm_shared_spill_pool_bytes, 0);
        }
    }

    // Graceful CPU-only fallback: bogus GPU adapter returns clean Err without panic
    let bogus_gpu = GpuAdapterInfo {
        id: "luid:deadbeef:cafebabe".to_owned(),
        adapter_luid: Some((-559_038_737, 0xCAFE_BABE)),
        name: "Non-Existent Virtual Accelerator".to_owned(),
        vendor: GpuVendor::Unknown(0xDEAD),
        vendor_id: 0xDEAD,
        device_id: 0xBEEF,
        memory_arch: GpuMemoryArchitecture::Discrete,
        compute_class: GpuComputeClass::GenericDiscrete,
        dedicated_vram_bytes: 8 * GIB,
        shared_system_memory_bytes: 0,
        local_budget_bytes: 7 * GIB,
        local_current_usage_bytes: 0,
        non_local_budget_bytes: 0,
        is_high_performance_preferred: false,
    };
    let res = benchmark_gpu_dx12(
        &bogus_gpu,
        &GpuBenchConfig::for_mode(BenchMode::Quick),
        None,
    );
    assert!(res.is_err());

    // Engine evaluates CPU-only cleanly when `gpu_benches` is empty after fallback
    let snap = SystemBenchmarkSnapshot {
        hardware: hw,
        cpu_bench: CpuBenchmarkResult {
            ram_bandwidth_gb_s: 25.0,
            ram_read_bandwidth_gb_s: Some(26.0),
            fp32_gflops: 300.0,
            int8_gops: Some(500.0),
            thermal_stability_ratio: Some(0.90),
            threads_used: 4,
            working_set_bytes: 96 * MIB,
            bypasses_l3_per_array: Some(true),
        },
        gpu_benches: Vec::new(),
    };
    let report = evaluate_system_lpr(
        &snap,
        None,
        LprBaseline::v1_0(),
        &CalibrationConfig::default(),
    );
    assert_eq!(report.primary_path.backend, BackendKind::CpuOnly);
    assert!(report.primary_path.interactive.max_params_b > 0.0);
}

#[cfg(feature = "gpu")]
#[test]
fn vulkan_software_adapter_filter_identifies_software_and_keeps_hardware() {
    use crate::bench::gpu_wgpu::is_software_vulkan_adapter;

    // Software / virtual rasterizers MUST return true.
    assert!(is_software_vulkan_adapter(
        wgpu::DeviceType::Cpu,
        0x10DE,
        0x2684,
        "Emulated Device"
    ));
    assert!(is_software_vulkan_adapter(
        wgpu::DeviceType::Other,
        0x10005,
        0x0000,
        "Mesa Software Adapter"
    ));
    assert!(is_software_vulkan_adapter(
        wgpu::DeviceType::VirtualGpu,
        0x1AE0,
        0xC0DE,
        "Google GPU"
    ));
    assert!(is_software_vulkan_adapter(
        wgpu::DeviceType::Other,
        0x1002,
        0x1234,
        "llvmpipe (LLVM 17.0.6, 256 bits)"
    ));
    assert!(is_software_vulkan_adapter(
        wgpu::DeviceType::Other,
        0x8086,
        0x0000,
        "Lavapipe Vulkan Driver"
    ));
    assert!(is_software_vulkan_adapter(
        wgpu::DeviceType::Other,
        0x0000,
        0x0000,
        "SwiftShader Device (Subzero)"
    ));
    assert!(is_software_vulkan_adapter(
        wgpu::DeviceType::Other,
        0x0000,
        0x0000,
        "softpipe"
    ));

    // Real discrete / integrated hardware adapters MUST return false.
    assert!(!is_software_vulkan_adapter(
        wgpu::DeviceType::DiscreteGpu,
        0x10DE,
        0x2684,
        "NVIDIA GeForce RTX 4090"
    ));
    assert!(!is_software_vulkan_adapter(
        wgpu::DeviceType::DiscreteGpu,
        0x1002,
        0x744C,
        "AMD Radeon RX 7900 XTX (RADV NAVI31)"
    ));
    assert!(!is_software_vulkan_adapter(
        wgpu::DeviceType::IntegratedGpu,
        0x8086,
        0xA7A0,
        "Intel(R) Iris(R) Xe Graphics (RPL-P)"
    ));
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_pci_and_vk_ordinal_matching_disambiguates_linux_multi_gpu_and_rejects_software() {
    use crate::bench::gpu_wgpu::{AdapterMatchCandidate, select_matching_adapter_index};
    use crate::platform::{GpuAdapterInfo, GpuComputeClass, GpuMemoryArchitecture, GpuVendor};

    let make_linux_target = |id: &str, vendor: u32, dev: u32, name: &str| GpuAdapterInfo {
        id: id.to_owned(),
        adapter_luid: None,
        name: name.to_owned(),
        vendor: GpuVendor::from_pci_vendor_id(vendor),
        vendor_id: vendor,
        device_id: dev,
        memory_arch: GpuMemoryArchitecture::Discrete,
        compute_class: GpuComputeClass::NvidiaTensor,
        dedicated_vram_bytes: 24 * GIB,
        shared_system_memory_bytes: 0,
        local_budget_bytes: 22 * GIB,
        local_current_usage_bytes: 0,
        non_local_budget_bytes: 0,
        is_high_performance_preferred: true,
    };

    // 1. `pci:<bus_id>` case-insensitive matching & software exclusion.
    let pci_candidates = vec![
        AdapterMatchCandidate {
            luid: None,
            pci_bus_id: Some("0000:01:00.0".to_owned()),
            vendor_id: 0x10005,
            device_id: 0x0000,
            name: "llvmpipe".to_owned(),
            is_software_or_cpu: true,
        },
        AdapterMatchCandidate {
            luid: None,
            pci_bus_id: Some("0000:03:00.0".to_owned()),
            vendor_id: 0x10DE,
            device_id: 0x2684,
            name: "NVIDIA GeForce RTX 4090".to_owned(),
            is_software_or_cpu: false,
        },
        AdapterMatchCandidate {
            luid: None,
            pci_bus_id: Some("0000:04:00.0".to_owned()),
            vendor_id: 0x10DE,
            device_id: 0x2684,
            name: "NVIDIA GeForce RTX 4090".to_owned(),
            is_software_or_cpu: false,
        },
    ];

    let second_pci = make_linux_target(
        "pci:0000:04:00.0",
        0x10DE,
        0x2684,
        "NVIDIA GeForce RTX 4090",
    );
    assert_eq!(
        select_matching_adapter_index(&second_pci, &pci_candidates),
        Some(2)
    );

    // Case-insensitive PCI bus ID match (`0000:03:00.0` vs `0000:03:00.0` uppercase hex).
    let upper_pci = make_linux_target(
        "pci:0000:03:00.0",
        0x10DE,
        0x2684,
        "NVIDIA GeForce RTX 4090",
    );
    assert_eq!(
        select_matching_adapter_index(&upper_pci, &pci_candidates),
        Some(1)
    );
    let upper_hex_candidates = vec![AdapterMatchCandidate {
        luid: None,
        pci_bus_id: Some("0000:AB:00.0".to_owned()),
        vendor_id: 0x10DE,
        device_id: 0x2684,
        name: "NVIDIA GeForce RTX 4090".to_owned(),
        is_software_or_cpu: false,
    }];
    let lower_hex_target = make_linux_target(
        "pci:0000:ab:00.0",
        0x10DE,
        0x2684,
        "NVIDIA GeForce RTX 4090",
    );
    assert_eq!(
        select_matching_adapter_index(&lower_hex_target, &upper_hex_candidates),
        Some(0)
    );

    // Software candidate at `pci:0000:01:00.0` must be excluded even on exact PCI bus ID match.
    let sw_pci = make_linux_target("pci:0000:01:00.0", 0x10005, 0x0000, "llvmpipe");
    assert_eq!(
        select_matching_adapter_index(&sw_pci, &pci_candidates),
        None
    );

    // 2. `vk:<ordinal>:<vendor>:<device>` ordinal disambiguation on identical GPUs without PCI bus info.
    let vk_candidates = vec![
        AdapterMatchCandidate {
            luid: None,
            pci_bus_id: None,
            vendor_id: 0x10005,
            device_id: 0x0000,
            name: "llvmpipe".to_owned(),
            is_software_or_cpu: true,
        },
        AdapterMatchCandidate {
            luid: None,
            pci_bus_id: None,
            vendor_id: 0x10DE,
            device_id: 0x2684,
            name: "NVIDIA GeForce RTX 4090".to_owned(),
            is_software_or_cpu: false,
        },
        AdapterMatchCandidate {
            luid: None,
            pci_bus_id: None,
            vendor_id: 0x8086,
            device_id: 0xA7A0,
            name: "Intel(R) Iris(R) Xe Graphics".to_owned(),
            is_software_or_cpu: false,
        },
        AdapterMatchCandidate {
            luid: None,
            pci_bus_id: None,
            vendor_id: 0x10DE,
            device_id: 0x2684,
            name: "NVIDIA GeForce RTX 4090".to_owned(),
            is_software_or_cpu: false,
        },
    ];

    let vk_ord_0 = make_linux_target("vk:0:10de:2684", 0x10DE, 0x2684, "NVIDIA GeForce RTX 4090");
    let vk_ord_2 = make_linux_target("vk:2:10de:2684", 0x10DE, 0x2684, "NVIDIA GeForce RTX 4090");
    let vk_igpu = make_linux_target(
        "vk:1:8086:a7a0",
        0x8086,
        0xA7A0,
        "Intel(R) Iris(R) Xe Graphics",
    );
    assert_eq!(
        select_matching_adapter_index(&vk_ord_0, &vk_candidates),
        Some(1)
    );
    assert_eq!(
        select_matching_adapter_index(&vk_ord_2, &vk_candidates),
        Some(3)
    );
    assert_eq!(
        select_matching_adapter_index(&vk_igpu, &vk_candidates),
        Some(2)
    );

    // Explicit `pci:` mismatch must NOT cross-match a different PCI device.
    let missing_pci = make_linux_target(
        "pci:0000:09:00.0",
        0x10DE,
        0x2684,
        "NVIDIA GeForce RTX 4090",
    );
    assert_eq!(
        select_matching_adapter_index(&missing_pci, &pci_candidates),
        None
    );

    // Explicit `vk:` ordinal mismatch MUST return None rather than cross-matching ordinal 0.
    let missing_vk = make_linux_target("vk:9:10de:2684", 0x10DE, 0x2684, "NVIDIA GeForce RTX 4090");
    assert_eq!(
        select_matching_adapter_index(&missing_vk, &vk_candidates),
        None
    );
    let wrong_vk = make_linux_target("vk:1:10de:2684", 0x10DE, 0x2684, "NVIDIA GeForce RTX 4090");
    assert_eq!(
        select_matching_adapter_index(&wrong_vk, &vk_candidates),
        None
    );
}
