//! Unit tests for terminal formatting, color policy, JSON schema v1.0, and disclosures.

use crate::cli::CliOptions;
use crate::engine::lpr::{LprBaseline, evaluate_system_lpr};
use crate::engine::roofline::{BYTES_PER_GIB, CalibrationConfig};
use crate::output::json::{CliJsonReport, JSON_SCHEMA_VERSION};
use crate::output::terminal::{render_terminal_report, select_curated_models, should_use_color};
use crate::platform::{
    CpuBenchmarkResult, CpuInfo, GpuAdapterInfo, GpuBenchmarkResult, GpuComputeClass,
    GpuMemoryArchitecture, GpuVendor, MemoryInfo, SystemBenchmarkSnapshot, SystemHardwareInfo,
};
use crate::registry::ModelRegistry;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

fn assert_strictly_plain_ascii(text: &str) {
    assert!(
        !text.contains("\x1b["),
        "unexpected ANSI escape in no-color output"
    );
    assert!(
        text.is_ascii(),
        "output must contain zero emojis or non-ASCII fluff"
    );
}

fn snap_rtx_4090() -> SystemBenchmarkSnapshot {
    SystemBenchmarkSnapshot {
        hardware: SystemHardwareInfo {
            cpu: CpuInfo {
                brand: "AMD Ryzen 9 7950X".to_owned(),
                physical_cores: 16,
                p_cores: 16,
                e_cores: 0,
                logical_threads: 32,
                l3_cache_bytes: 64 * MIB,
                has_avx2: true,
                has_fma: true,
                has_avx512: true,
                has_vnni: true,
                has_neon: false,
            },
            memory: MemoryInfo {
                total_phys_bytes: 64 * GIB,
                avail_phys_bytes: 54 * GIB,
            },
            gpus: vec![GpuAdapterInfo {
                id: "luid:00000000:00004090".to_owned(),
                adapter_luid: Some((0, 0x4090)),
                name: "NVIDIA GeForce RTX 4090".to_owned(),
                vendor: GpuVendor::Nvidia,
                vendor_id: 0x10DE,
                device_id: 0x2684,
                memory_arch: GpuMemoryArchitecture::Discrete,
                compute_class: GpuComputeClass::NvidiaTensor,
                dedicated_vram_bytes: 24 * GIB,
                shared_system_memory_bytes: 32 * GIB,
                local_budget_bytes: (22.8 * BYTES_PER_GIB) as u64,
                local_current_usage_bytes: 0,
                non_local_budget_bytes: 32 * GIB,
                is_high_performance_preferred: true,
            }],
        },
        cpu_bench: CpuBenchmarkResult {
            ram_bandwidth_gb_s: 72.0,
            ram_read_bandwidth_gb_s: Some(74.0),
            fp32_gflops: 1_800.0,
            int8_gops: Some(8_500.0),
            thermal_stability_ratio: Some(0.98),
            threads_used: 16,
            working_set_bytes: 384 * MIB,
            bypasses_l3_per_array: Some(true),
        },
        gpu_benches: vec![GpuBenchmarkResult {
            adapter_id: "luid:00000000:00004090".to_owned(),
            vram_bandwidth_gb_s: 880.0,
            fp32_gflops: 78_000.0,
            pcie_h2d_gb_s: Some(26.5),
            pcie_d2h_gb_s: Some(26.0),
            buffer_size_bytes: 256 * MIB,
            thermal_stability_ratio: Some(1.0),
        }],
    }
}

fn snap_rtx_4060_8gb() -> SystemBenchmarkSnapshot {
    SystemBenchmarkSnapshot {
        hardware: SystemHardwareInfo {
            cpu: CpuInfo {
                brand: "AMD Ryzen 5 5600X".to_owned(),
                physical_cores: 6,
                p_cores: 6,
                e_cores: 0,
                logical_threads: 12,
                l3_cache_bytes: 32 * MIB,
                has_avx2: true,
                has_fma: true,
                has_avx512: false,
                has_vnni: false,
                has_neon: false,
            },
            memory: MemoryInfo {
                total_phys_bytes: 16 * GIB,
                avail_phys_bytes: 13 * GIB,
            },
            gpus: vec![GpuAdapterInfo {
                id: "luid:00000000:00004060".to_owned(),
                adapter_luid: Some((0, 0x4060)),
                name: "NVIDIA GeForce RTX 4060".to_owned(),
                vendor: GpuVendor::Nvidia,
                vendor_id: 0x10DE,
                device_id: 0x2882,
                memory_arch: GpuMemoryArchitecture::Discrete,
                compute_class: GpuComputeClass::NvidiaTensor,
                dedicated_vram_bytes: 8 * GIB,
                shared_system_memory_bytes: 8 * GIB,
                local_budget_bytes: (7.2 * BYTES_PER_GIB) as u64,
                local_current_usage_bytes: 0,
                non_local_budget_bytes: 8 * GIB,
                is_high_performance_preferred: true,
            }],
        },
        cpu_bench: CpuBenchmarkResult {
            ram_bandwidth_gb_s: 40.0,
            ram_read_bandwidth_gb_s: Some(42.0),
            fp32_gflops: 700.0,
            int8_gops: Some(1_600.0),
            thermal_stability_ratio: Some(0.95),
            threads_used: 6,
            working_set_bytes: 384 * MIB,
            bypasses_l3_per_array: Some(true),
        },
        gpu_benches: vec![GpuBenchmarkResult {
            adapter_id: "luid:00000000:00004060".to_owned(),
            vram_bandwidth_gb_s: 235.0,
            fp32_gflops: 14_200.0,
            pcie_h2d_gb_s: Some(12.8),
            pcie_d2h_gb_s: Some(12.6),
            buffer_size_bytes: 192 * MIB,
            thermal_stability_ratio: Some(1.0),
        }],
    }
}

fn snap_ryzen_5300u_uma() -> SystemBenchmarkSnapshot {
    SystemBenchmarkSnapshot {
        hardware: SystemHardwareInfo {
            cpu: CpuInfo {
                brand: "AMD Ryzen 3 5300U with Radeon Graphics".to_owned(),
                physical_cores: 4,
                p_cores: 4,
                e_cores: 0,
                logical_threads: 8,
                l3_cache_bytes: 4 * MIB,
                has_avx2: true,
                has_fma: true,
                has_avx512: false,
                has_vnni: false,
                has_neon: false,
            },
            memory: MemoryInfo {
                total_phys_bytes: 11_597 * MIB,
                avail_phys_bytes: 5_700 * MIB,
            },
            gpus: vec![GpuAdapterInfo {
                id: "luid:00000000:0000164c".to_owned(),
                adapter_luid: Some((0, 0x164C)),
                name: "AMD Radeon(TM) Graphics".to_owned(),
                vendor: GpuVendor::Amd,
                vendor_id: 0x1002,
                device_id: 0x164C,
                memory_arch: GpuMemoryArchitecture::UnifiedUma,
                compute_class: GpuComputeClass::LegacyNonMatrix,
                dedicated_vram_bytes: 495 * MIB,
                shared_system_memory_bytes: 5_798 * MIB,
                local_budget_bytes: 5_723 * MIB,
                local_current_usage_bytes: 0,
                non_local_budget_bytes: 0,
                is_high_performance_preferred: true,
            }],
        },
        cpu_bench: CpuBenchmarkResult {
            ram_bandwidth_gb_s: 26.0,
            ram_read_bandwidth_gb_s: Some(27.5),
            fp32_gflops: 325.0,
            int8_gops: Some(550.0),
            thermal_stability_ratio: Some(0.92),
            threads_used: 4,
            working_set_bytes: 96 * MIB,
            bypasses_l3_per_array: Some(true),
        },
        gpu_benches: vec![GpuBenchmarkResult {
            adapter_id: "luid:00000000:0000164c".to_owned(),
            vram_bandwidth_gb_s: 19.0,
            fp32_gflops: 780.0,
            pcie_h2d_gb_s: None,
            pcie_d2h_gb_s: None,
            buffer_size_bytes: 192 * MIB,
            thermal_stability_ratio: Some(0.85),
        }],
    }
}

#[test]
fn color_policy_honors_no_color_flag_env_and_tty() {
    assert!(should_use_color(false, true, None, true));
    assert!(!should_use_color(true, true, None, true));
    assert!(!should_use_color(false, false, None, true));
    assert!(!should_use_color(false, true, Some("1"), true));
    assert!(!should_use_color(false, true, Some("0"), true));
    assert!(should_use_color(false, true, Some(""), true));
    assert!(!should_use_color(false, true, None, false));
}

#[test]
fn terminal_render_rtx_4090_explain_and_no_color_clean() {
    let reg = ModelRegistry::load_embedded().unwrap();
    let cfg = CalibrationConfig::default();
    let snap = snap_rtx_4090();
    let mut opts = CliOptions::default();
    let baseline = LprBaseline::for_workload(opts.quant, opts.context_tokens);
    let lpr = evaluate_system_lpr(&snap, Some(0), baseline, &cfg);
    let models = reg.evaluate_all(&snap, Some(0), opts.quant, opts.context_tokens, &cfg);

    // No-color default curated render
    let plain = render_terminal_report(&opts, &snap, &lpr, &models, &cfg, false);
    assert_strictly_plain_ascii(&plain);
    assert!(plain.contains("Rating: LPR-"));
    assert!(plain.contains("Qwen2.5-32B-Instruct"));
    assert!(plain.contains("Realtime"));
    assert!(plain.contains("Showing "));
    assert!(!plain.contains("omitted"));
    assert!(!plain.contains("ROOFLINE METHODOLOGY"));
    assert!(!plain.contains("Memory Breakdown & llama.cpp Inference Flags"));
    assert!(!plain.contains("Ovhd"));
    assert!(!plain.contains("Context Limit:"));

    // Color render emits ANSI codes cleanly
    let colored = render_terminal_report(&opts, &snap, &lpr, &models, &cfg, true);
    assert!(colored.contains("\x1b["));

    // --explain render shows all 70 models and full Roofline formulas + calibration
    opts.explain = true;
    let explained = render_terminal_report(&opts, &snap, &lpr, &models, &cfg, false);
    assert_strictly_plain_ascii(&explained);
    assert!(explained.contains("ROOFLINE METHODOLOGY & CALIBRATION (--explain)"));
    assert!(explained.contains("M_req"));
    assert!(explained.contains("TPS_decode"));
    assert!(explained.contains("eta_bw"));
    assert!(explained.contains("k_comp_vs_fp32"));
    for m in &reg.models {
        assert!(
            explained.contains(&m.name),
            "--explain must list all 70 models (missing {})",
            m.name
        );
    }
}

#[test]
fn terminal_render_rtx_4060_shows_hybrid_ngl_and_wddm_spill_warning() {
    let reg = ModelRegistry::load_embedded().unwrap();
    let cfg = CalibrationConfig::default();
    let snap = snap_rtx_4060_8gb();
    let opts = CliOptions::default();
    let baseline = LprBaseline::for_workload(opts.quant, opts.context_tokens);
    let lpr = evaluate_system_lpr(&snap, Some(0), baseline, &cfg);
    let models = reg.evaluate_all(&snap, Some(0), opts.quant, opts.context_tokens, &cfg);

    let rendered = render_terminal_report(&opts, &snap, &lpr, &models, &cfg, false);
    assert_strictly_plain_ascii(&rendered);
    assert!(rendered.contains("Hybrid (-ngl "));
    assert!(rendered.contains("WDDM Shared GPU Memory spill"));
    assert!(rendered.contains("e.g., dropping "));
    assert!(rendered.contains("PCIe H2D 12.8 / D2H 12.6 GB/s"));
}

#[test]
fn explain_quant_surcharge_and_prefill_range_boundary_are_exact() {
    use crate::engine::quant::QuantFormat;

    let reg = ModelRegistry::load_embedded().unwrap();
    let cfg = CalibrationConfig::default();

    // 1. Q8_0 --explain MUST NOT claim `+0.08 bpw` tied-vocab surcharge (only Q4_K_M / Q3_K_M have it)
    let snap_q8 = snap_rtx_4090();
    let opts_q8 = CliOptions {
        quant: QuantFormat::Q8_0,
        explain: true,
        ..CliOptions::default()
    };
    let lpr_q8 = evaluate_system_lpr(
        &snap_q8,
        Some(0),
        LprBaseline::for_workload(opts_q8.quant, opts_q8.context_tokens),
        &cfg,
    );
    let models_q8 = reg.evaluate_all(
        &snap_q8,
        Some(0),
        opts_q8.quant,
        opts_q8.context_tokens,
        &cfg,
    );
    let rendered_q8 = render_terminal_report(&opts_q8, &snap_q8, &lpr_q8, &models_q8, &cfg, false);
    assert_strictly_plain_ascii(&rendered_q8);
    assert!(rendered_q8.contains("Quantization: Q8_0 (effective 8.51 bpw vs 8.5000 pure block)"));
    assert!(!rendered_q8.contains("+0.08 bpw"));

    // 2. Prefill-bound CPU with practical_decode_cap in [1.8, 2.0) MUST render "up to ~1.9B", NEVER "~1B-1B"
    let mut snap_mid = snap_ryzen_5300u_uma();
    snap_mid.hardware.gpus.clear();
    snap_mid.gpu_benches.clear();
    snap_mid.cpu_bench.ram_bandwidth_gb_s = 9.5; // yields Usable p_bw_b ~ 1.88B at Q4_K_M @ 4096
    snap_mid.cpu_bench.int8_gops = Some(300.0);
    let opts_q4 = CliOptions::default();
    let lpr_mid = evaluate_system_lpr(
        &snap_mid,
        None,
        LprBaseline::for_workload(opts_q4.quant, opts_q4.context_tokens),
        &cfg,
    );
    let cap = lpr_mid
        .primary_path
        .usable
        .p_bw_b
        .min(lpr_mid.primary_path.usable.p_mem_b);
    assert!(
        (1.8..1.94).contains(&cap),
        "test fixture practical_decode_cap expected in [1.8, 1.94), got {cap:.3}"
    );
    let models_mid = reg.evaluate_all(&snap_mid, None, opts_q4.quant, opts_q4.context_tokens, &cfg);
    let rendered_mid =
        render_terminal_report(&opts_q4, &snap_mid, &lpr_mid, &models_mid, &cfg, false);
    assert_strictly_plain_ascii(&rendered_mid);
    assert!(!rendered_mid.contains("~1B-1B"));
    assert!(rendered_mid.contains(&format!("up to ~{cap:.1}B")));
}

#[test]
fn terminal_render_ryzen_5300u_uma_explains_prefill_bound_and_practical_decode_range() {
    let reg = ModelRegistry::load_embedded().unwrap();
    let cfg = CalibrationConfig::default();
    let snap = snap_ryzen_5300u_uma();
    let opts = CliOptions::default();
    let baseline = LprBaseline::for_workload(opts.quant, opts.context_tokens);
    let lpr = evaluate_system_lpr(&snap, Some(0), baseline, &cfg);
    let models = reg.evaluate_all(&snap, Some(0), opts.quant, opts.context_tokens, &cfg);

    let rendered = render_terminal_report(&opts, &snap, &lpr, &models, &cfg, false);
    assert_strictly_plain_ascii(&rendered);
    assert!(rendered.contains("Prompt processing speed"));
    assert!(rendered.contains("decode at readable speeds (>= 6 t/s)"));
    assert!(rendered.contains("Slow Prompt"));
    assert!(rendered.contains("Unified UMA"));
    assert!(rendered.contains("PCIe N/A (UMA)"));
}

#[test]
fn json_schema_v1_round_trips_with_all_70_models() {
    let reg = ModelRegistry::load_embedded().unwrap();
    let cfg = CalibrationConfig::default();
    let snap = snap_rtx_4060_8gb();
    let opts = CliOptions::default();
    let baseline = LprBaseline::for_workload(opts.quant, opts.context_tokens);
    let lpr = evaluate_system_lpr(&snap, Some(0), baseline, &cfg);
    let models = reg.evaluate_all(&snap, Some(0), opts.quant, opts.context_tokens, &cfg);

    let payload = CliJsonReport::build(&opts, &snap, &lpr, &models);
    assert_eq!(payload.schema_version, JSON_SCHEMA_VERSION);
    assert_eq!(payload.models.len(), 70);

    let json_str = payload.to_json_pretty().expect("serialize CliJsonReport");
    let decoded: CliJsonReport =
        serde_json::from_str(&json_str).expect("deserialize CliJsonReport");

    // Exact structural parity + 1e-12 float parity + idempotent re-serialization
    assert_eq!(decoded.schema_version, payload.schema_version);
    assert_eq!(decoded.tool_version, payload.tool_version);
    assert_eq!(decoded.options, payload.options);
    assert_eq!(decoded.hardware, payload.hardware);
    assert_eq!(decoded.benchmarks, payload.benchmarks);
    assert_eq!(decoded.lpr.spec_version, payload.lpr.spec_version);
    assert_eq!(decoded.lpr.baseline, payload.lpr.baseline);
    assert_eq!(decoded.lpr.memory_accounting, payload.lpr.memory_accounting);
    assert!(
        (decoded.lpr.primary_path.interactive.max_params_b
            - payload.lpr.primary_path.interactive.max_params_b)
            .abs()
            <= 1e-12
    );
    assert_eq!(decoded.models.len(), 70);
    for (got, want) in decoded.models.iter().zip(payload.models.iter()) {
        assert_eq!(got.name, want.name);
        assert_eq!(got.repo_id, want.repo_id);
        assert_eq!(got.status, want.status);
        assert_eq!(got.evaluation.placement, want.evaluation.placement);
        assert_eq!(
            got.evaluation.memory_requirement,
            want.evaluation.memory_requirement
        );
        assert!((got.evaluation.decode_tps - want.evaluation.decode_tps).abs() <= 1e-12);
    }
    // Second round-trip is bit-exact after decimal normalization
    let json_str2 = decoded.to_json_pretty().unwrap();
    let decoded2: CliJsonReport = serde_json::from_str(&json_str2).unwrap();
    assert_eq!(decoded2, decoded);
}

#[test]
fn kv_quant_and_custom_prompt_propagate_through_lpr_terminal_and_legacy_json() {
    use crate::engine::quant::KvCacheDtype;

    let reg = ModelRegistry::load_embedded().unwrap();
    let cfg = CalibrationConfig::default();
    let snap = snap_rtx_4090();

    // Test prompt > context/2 (3072 > 2048) and Q8_0 KV cache
    let opts = CliOptions {
        context_tokens: 4096,
        prompt_tokens: Some(3072),
        kv_quant: KvCacheDtype::Q8_0,
        explain: true,
        ..CliOptions::default()
    };
    let baseline_f16 =
        LprBaseline::for_workload_with_options(opts.quant, 4096, KvCacheDtype::F16, 3072);
    let baseline_q8 =
        LprBaseline::for_workload_with_options(opts.quant, 4096, KvCacheDtype::Q8_0, 3072);
    assert_eq!(baseline_q8.prompt_tokens, 3072);
    assert_eq!(baseline_q8.decode_kv_eval_tokens, 3072); // >= prompt_tokens
    assert_eq!(baseline_f16.decode_kv_eval_tokens, 3072);

    let lpr_f16 = evaluate_system_lpr(&snap, Some(0), baseline_f16, &cfg);
    let lpr_q8 = evaluate_system_lpr(&snap, Some(0), baseline_q8, &cfg);
    assert!(lpr_q8.primary_path.interactive.p_mem_b >= lpr_f16.primary_path.interactive.p_mem_b);

    let models_f16 = reg.evaluate_all_with_options(
        &snap,
        Some(0),
        opts.quant,
        4096,
        3072,
        KvCacheDtype::F16,
        &cfg,
    );
    let models_q8 = reg.evaluate_all_with_options(
        &snap,
        Some(0),
        opts.quant,
        4096,
        3072,
        KvCacheDtype::Q8_0,
        &cfg,
    );
    let qwen7_f16 = models_f16
        .iter()
        .find(|m| m.repo_id == "Qwen/Qwen2.5-7B-Instruct")
        .unwrap();
    let qwen7_q8 = models_q8
        .iter()
        .find(|m| m.repo_id == "Qwen/Qwen2.5-7B-Instruct")
        .unwrap();
    let ratio = qwen7_q8.evaluation.memory_requirement.kv_cache_bytes as f64
        / qwen7_f16.evaluation.memory_requirement.kv_cache_bytes as f64;
    assert!(
        (ratio - 0.53125).abs() < 1e-3,
        "expected Q8_0/F16 KV ratio 0.53125, got {ratio}"
    );

    let rendered = render_terminal_report(&opts, &snap, &lpr_q8, &models_q8, &cfg, false);
    assert_strictly_plain_ascii(&rendered);
    assert!(rendered.contains("(KV q8_0)"));
    assert!(rendered.contains("CAPACITY TIERS (Q4_K_M @ 4096 ctx, 3K prompt) (KV q8_0)"));
    assert!(
        rendered.contains("COMPATIBLE OPEN-WEIGHT MODELS (Q4_K_M @ 4096 ctx, 3K prompt) (KV q8_0)")
    );
    assert!(rendered.contains("3K Prompt"));
    assert!(rendered.contains("KV: Q8_0 (1.0625 B/elem)"));
    assert!(!rendered.contains("KV: F16 (2.0 B/elem)"));

    // Verify backward-compatible deserialization of schema v1.0 JSON missing `kv_quant`
    let payload = CliJsonReport::build(&opts, &snap, &lpr_q8, &models_q8);
    assert_eq!(payload.options.kv_quant, "q8_0");
    assert_eq!(payload.options.prompt_tokens, 3072);
    let mut raw_val: serde_json::Value = serde_json::to_value(&payload).unwrap();
    raw_val["options"]
        .as_object_mut()
        .unwrap()
        .remove("kv_quant");
    let legacy: CliJsonReport = serde_json::from_value(raw_val).unwrap();
    assert_eq!(legacy.options.kv_quant, "f16");
}

#[test]
fn low_memory_curated_summary_caps_and_dims_too_large_while_keeping_slow_red() {
    use crate::registry::ModelStatus;

    let reg = ModelRegistry::load_embedded().unwrap();
    let cfg = CalibrationConfig::default();

    // Low-memory, low-bandwidth CPU-only snapshot: fits at least one small model at Slow
    // (< 6 t/s) while putting most curated anchor models in TooLarge.
    let mut snap = snap_ryzen_5300u_uma();
    snap.hardware.gpus.clear();
    snap.gpu_benches.clear();
    snap.hardware.memory.avail_phys_bytes = 2_800 * MIB;
    snap.cpu_bench.ram_bandwidth_gb_s = 6.0;
    snap.cpu_bench.ram_read_bandwidth_gb_s = Some(6.0);
    snap.cpu_bench.int8_gops = Some(150.0);

    let mut opts = CliOptions::default();
    let baseline = LprBaseline::for_workload(opts.quant, opts.context_tokens);
    let lpr = evaluate_system_lpr(&snap, None, baseline, &cfg);
    let models = reg.evaluate_all(&snap, None, opts.quant, opts.context_tokens, &cfg);

    // Curated slice keeps <= 2 TooLarge rows (specifically the 2 smallest by memory)
    // and preserves every fitting model from the curated anchor set.
    let curated = select_curated_models(&models);
    let curated_too_large: Vec<_> = curated
        .iter()
        .filter(|m| m.status == ModelStatus::TooLarge)
        .collect();
    assert_eq!(
        curated_too_large.len(),
        2,
        "expected exactly 2 nearest TooLarge rows on low-memory snapshot"
    );
    assert!(
        curated.iter().any(|m| m.status == ModelStatus::Slow),
        "expected at least one Slow model in fixture to verify red badge styling"
    );

    let max_kept_too_large_bytes = curated_too_large
        .iter()
        .map(|m| m.evaluation.memory_requirement.total_required_bytes)
        .max()
        .unwrap();
    let plain = render_terminal_report(&opts, &snap, &lpr, &models, &cfg, false);
    assert_strictly_plain_ascii(&plain);
    assert_eq!(plain.matches("Too Large").count(), 2); // exactly 2 table rows
    assert!(plain.contains("larger summary rows omitted). Re-run with --explain to show all 70 models and Roofline math."));
    assert!(!plain.contains("Llama-3.3-70B-Instruct"));
    for m in &models {
        if m.status == ModelStatus::TooLarge
            && m.evaluation.memory_requirement.total_required_bytes > max_kept_too_large_bytes
        {
            assert!(
                !curated.iter().any(|c| c.repo_id == m.repo_id),
                "larger TooLarge model {} should be omitted from default curated table",
                m.repo_id
            );
        }
    }

    // Colorized render: TooLarge is dimmed (SGR 2), NOT red (SGR 31); Slow stays red (SGR 31).
    let colored = render_terminal_report(&opts, &snap, &lpr, &models, &cfg, true);
    assert!(colored.contains("\x1b[2mToo Large"));
    assert!(!colored.contains("\x1b[31mToo Large"));
    assert!(colored.contains("\x1b[31mSlow "));

    // Singular footer wording ("1 larger summary row omitted") when exactly 3 curated TooLarge exist.
    let three_too_large_subset: Vec<_> = curated
        .iter()
        .cloned()
        .cloned()
        .chain(
            models
                .iter()
                .find(|m| {
                    m.status == ModelStatus::TooLarge
                        && !curated.iter().any(|c| c.repo_id == m.repo_id)
                        && crate::output::terminal::CURATED_ANCHOR_REPOS
                            .contains(&m.repo_id.as_str())
                })
                .cloned(),
        )
        .collect();
    let singular_plain =
        render_terminal_report(&opts, &snap, &lpr, &three_too_large_subset, &cfg, false);
    assert!(
        singular_plain.contains("(1 larger summary row omitted)."),
        "expected singular wording in footer, got:\n{singular_plain}"
    );

    // Display filters (--fits / --arch / --family) bypass curated cap & handle empty results cleanly.
    let mut filter_opts = CliOptions {
        fits_only: true,
        ..CliOptions::default()
    };
    let fitted: Vec<_> = models
        .iter()
        .filter(|m| filter_opts.matches_model(m))
        .cloned()
        .collect();
    assert!(!fitted.is_empty());
    assert!(fitted.iter().all(|m| m.status != ModelStatus::TooLarge));
    let fitted_plain = render_terminal_report(&filter_opts, &snap, &lpr, &fitted, &cfg, false);
    assert!(!fitted_plain.contains("Too Large"));
    assert!(!fitted_plain.contains("Showing "));

    filter_opts.family_filter = Some("nonexistent-family-xyz".to_owned());
    let empty_filtered: Vec<_> = models
        .iter()
        .filter(|m| filter_opts.matches_model(m))
        .cloned()
        .collect();
    let empty_plain =
        render_terminal_report(&filter_opts, &snap, &lpr, &empty_filtered, &cfg, false);
    assert!(empty_plain.contains("No models matched the active filters"));

    // --explain still lists all 70 models without the curated truncation footer.
    opts.explain = true;
    let explained = render_terminal_report(&opts, &snap, &lpr, &models, &cfg, false);
    assert_strictly_plain_ascii(&explained);
    assert!(!explained.contains("Showing "));
    for m in &reg.models {
        assert!(
            explained.contains(&m.name),
            "--explain must list all 70 models (missing {})",
            m.name
        );
    }

    // --json still contains all 70 models at schema_version = "1.0".
    let payload = CliJsonReport::build(&opts, &snap, &lpr, &models);
    assert_eq!(payload.schema_version, JSON_SCHEMA_VERSION);
    assert_eq!(payload.models.len(), 70);
}

#[test]
fn explain_renders_memory_breakdown_and_llama_cpp_flags_across_all_placements() {
    use crate::engine::quant::{KvCacheDtype, QuantFormat};
    use crate::engine::roofline::{BYTES_PER_MIB, ExecutionPlacement};

    fn fmt_expected(bytes: u64) -> String {
        if bytes == 0 {
            "0.0 MiB".to_owned()
        } else if bytes < BYTES_PER_GIB as u64 {
            let mib = bytes as f64 / BYTES_PER_MIB;
            if mib < 0.01 {
                "<0.01 MiB".to_owned()
            } else if mib < 1.0 {
                format!("{mib:.2} MiB")
            } else {
                format!("{mib:.1} MiB")
            }
        } else {
            format!("{:.2} GiB", bytes as f64 / BYTES_PER_GIB)
        }
    }

    fn breakdown_line<'a>(rendered: &'a str, model_name: &str, exceeds: bool) -> &'a str {
        let section = rendered
            .split("Memory Breakdown & llama.cpp Inference Flags")
            .nth(1)
            .expect("missing explain memory breakdown section");
        let label = if exceeds {
            format!("{model_name} *")
        } else {
            model_name.to_owned()
        };
        section
            .lines()
            .find(|line| {
                let trimmed = line.trim_start();
                trimmed.starts_with(&label) && trimmed[label.len()..].starts_with("  ")
            })
            .unwrap_or_else(|| panic!("missing breakdown line for {label} in:\n{section}"))
    }

    let reg = ModelRegistry::load_embedded().unwrap();
    let cfg = CalibrationConfig::default();

    // 1. Default (non---explain) layout stays compact and excludes breakdown/flags/notes.
    let snap_4090 = snap_rtx_4090();
    let opts_default = CliOptions::default();
    let lpr_4090 = evaluate_system_lpr(
        &snap_4090,
        Some(0),
        LprBaseline::for_workload(opts_default.quant, opts_default.context_tokens),
        &cfg,
    );
    let models_4090 = reg.evaluate_all(
        &snap_4090,
        Some(0),
        opts_default.quant,
        opts_default.context_tokens,
        &cfg,
    );
    let default_rendered = render_terminal_report(
        &opts_default,
        &snap_4090,
        &lpr_4090,
        &models_4090,
        &cfg,
        false,
    );
    assert_strictly_plain_ascii(&default_rendered);
    assert!(!default_rendered.contains("Memory Breakdown & llama.cpp Inference Flags"));
    assert!(!default_rendered.contains("llama.cpp Flags"));
    assert!(!default_rendered.contains("Weights"));
    assert!(!default_rendered.contains("Ovhd"));
    assert!(!default_rendered.contains("Context Limit:"));
    assert!(!default_rendered.contains("-ngl 0 -c"));

    // 2. RTX 4090 Q4_K_M + F16 --explain: PureVram + DoesNotFit + F16 omits -ctk/-ctv + no FA note.
    let opts_explain = CliOptions {
        explain: true,
        ..CliOptions::default()
    };
    let exp_4090 = render_terminal_report(
        &opts_explain,
        &snap_4090,
        &lpr_4090,
        &models_4090,
        &cfg,
        false,
    );
    assert_strictly_plain_ascii(&exp_4090);
    assert!(
        exp_4090
            .contains("Memory Breakdown & llama.cpp Inference Flags (llama-cli / llama-server):")
    );
    assert!(exp_4090.contains("Weights"));
    assert!(exp_4090.contains("KV"));
    assert!(exp_4090.contains("Ovhd"));
    assert!(exp_4090.contains("1 GiB = 1024 MiB"));
    assert!(exp_4090.contains("config.json max_context"));
    assert!(exp_4090.contains("RULER-verified effective reasoning context length"));
    assert!(!exp_4090.contains("-ctk "));
    assert!(!exp_4090.contains("Flash Attention"));

    let qwen7 = models_4090
        .iter()
        .find(|m| m.repo_id == "Qwen/Qwen2.5-7B-Instruct")
        .unwrap();
    assert_eq!(qwen7.evaluation.placement, ExecutionPlacement::PureVram);
    let qwen7_mem = qwen7.evaluation.memory_requirement;
    assert_eq!(
        qwen7_mem.weights_bytes + qwen7_mem.kv_cache_bytes + qwen7_mem.runtime_overhead_bytes,
        qwen7_mem.total_required_bytes
    );
    let qwen7_line = breakdown_line(&exp_4090, &qwen7.name, qwen7.exceeds_native_context);
    assert!(qwen7_line.contains(&fmt_expected(qwen7_mem.weights_bytes)));
    assert!(qwen7_line.contains(&fmt_expected(qwen7_mem.kv_cache_bytes)));
    assert!(qwen7_line.contains(&fmt_expected(qwen7_mem.runtime_overhead_bytes)));
    assert!(qwen7_line.contains(&fmt_expected(qwen7_mem.total_required_bytes)));
    assert!(qwen7_line.contains(&format!(
        "-ngl {} -c 4096",
        qwen7.evaluation.recommended_ngl.unwrap()
    )));

    // Small model with MiB weights/KV (< 1 GiB) verifies MiB unit formatting.
    let gemma_270m = models_4090
        .iter()
        .find(|m| m.repo_id == "google/gemma-3-270m-it")
        .unwrap();
    let gemma_line = breakdown_line(
        &exp_4090,
        &gemma_270m.name,
        gemma_270m.exceeds_native_context,
    );
    assert!(
        gemma_line.contains("19.5 MiB"),
        "expected 19.5 MiB KV in: {gemma_line}"
    );
    assert!(
        gemma_line.contains(" MiB"),
        "expected MiB weights/ovhd in: {gemma_line}"
    );

    // 3. RTX 4090 Q8_0 KV + 16K context (exceeds native max_context for 4096/8192-ctx models).
    let opts_q8_ctx = CliOptions {
        context_tokens: 16_384,
        kv_quant: KvCacheDtype::Q8_0,
        explain: true,
        ..CliOptions::default()
    };
    let baseline_q8 = LprBaseline::for_workload_with_options(
        opts_q8_ctx.quant,
        opts_q8_ctx.context_tokens,
        opts_q8_ctx.kv_quant,
        opts_q8_ctx.effective_prompt_tokens(),
    );
    let lpr_q8 = evaluate_system_lpr(&snap_4090, Some(0), baseline_q8, &cfg);
    let models_q8 = reg.evaluate_all_with_options(
        &snap_4090,
        Some(0),
        opts_q8_ctx.quant,
        opts_q8_ctx.context_tokens,
        opts_q8_ctx.effective_prompt_tokens(),
        opts_q8_ctx.kv_quant,
        &cfg,
    );
    let exp_q8 = render_terminal_report(&opts_q8_ctx, &snap_4090, &lpr_q8, &models_q8, &cfg, false);
    assert_strictly_plain_ascii(&exp_q8);
    assert!(exp_q8.contains("-ctk q8_0 -ctv q8_0"));
    assert!(exp_q8.contains("requires Flash Attention"));
    let exceeded = models_q8
        .iter()
        .find(|m| {
            m.exceeds_native_context && m.evaluation.placement == ExecutionPlacement::PureVram
        })
        .expect("expected a fitting model exceeding native max_context at 16K");
    let exceeded_line = breakdown_line(&exp_q8, &exceeded.name, true);
    assert!(exceeded_line.contains(&format!(
        "-ngl {} -c 16384 -ctk q8_0 -ctv q8_0",
        exceeded.evaluation.recommended_ngl.unwrap()
    )));

    // 4. RTX 4060 8GB: HybridLayerSplit (-ngl K) + HybridMoeOffload (-ngl L -ncmoe K) + DoesNotFit (-).
    let snap_4060 = snap_rtx_4060_8gb();
    let lpr_4060 = evaluate_system_lpr(
        &snap_4060,
        Some(0),
        LprBaseline::for_workload(QuantFormat::Q4_K_M, 4096),
        &cfg,
    );
    let models_4060 = reg.evaluate_all(&snap_4060, Some(0), QuantFormat::Q4_K_M, 4096, &cfg);
    let exp_4060 = render_terminal_report(
        &opts_explain,
        &snap_4060,
        &lpr_4060,
        &models_4060,
        &cfg,
        false,
    );
    assert_strictly_plain_ascii(&exp_4060);
    assert!(exp_4060.contains("Hybrid rows sum GPU and CPU runtime reserves"));
    assert!(exp_4060.contains("DoesNotFit rows show the active device's memory requirement"));

    let hybrid_dense = models_4060
        .iter()
        .find(|m| {
            matches!(
                m.evaluation.placement,
                ExecutionPlacement::HybridLayerSplit { .. }
            )
        })
        .expect("expected HybridLayerSplit on RTX 4060 8GB");
    let hd_mem = hybrid_dense.evaluation.memory_requirement;
    assert_eq!(
        hd_mem.weights_bytes + hd_mem.kv_cache_bytes + hd_mem.runtime_overhead_bytes,
        hd_mem.total_required_bytes
    );
    let hd_line = breakdown_line(
        &exp_4060,
        &hybrid_dense.name,
        hybrid_dense.exceeds_native_context,
    );
    assert!(hd_line.contains(&fmt_expected(hd_mem.weights_bytes)));
    assert!(hd_line.contains(&fmt_expected(hd_mem.kv_cache_bytes)));
    assert!(hd_line.contains(&fmt_expected(hd_mem.runtime_overhead_bytes)));
    assert!(hd_line.contains(&fmt_expected(hd_mem.total_required_bytes)));
    assert!(hd_line.contains(&format!(
        "-ngl {} -c 4096",
        hybrid_dense.evaluation.recommended_ngl.unwrap()
    )));
    assert!(!hd_line.contains("-ncmoe"));

    let hybrid_moe = models_4060
        .iter()
        .find(|m| {
            matches!(
                m.evaluation.placement,
                ExecutionPlacement::HybridMoeOffload { .. }
            )
        })
        .expect("expected HybridMoeOffload on RTX 4060 8GB");
    let hm_mem = hybrid_moe.evaluation.memory_requirement;
    assert_eq!(
        hm_mem.weights_bytes + hm_mem.kv_cache_bytes + hm_mem.runtime_overhead_bytes,
        hm_mem.total_required_bytes
    );
    let hm_ngl = hybrid_moe.evaluation.recommended_ngl.unwrap();
    let hm_ncmoe = hybrid_moe.evaluation.recommended_ncmoe.unwrap();
    let hm_line = breakdown_line(
        &exp_4060,
        &hybrid_moe.name,
        hybrid_moe.exceeds_native_context,
    );
    assert!(hm_line.contains(&fmt_expected(hm_mem.weights_bytes)));
    assert!(hm_line.contains(&fmt_expected(hm_mem.kv_cache_bytes)));
    assert!(hm_line.contains(&fmt_expected(hm_mem.runtime_overhead_bytes)));
    assert!(hm_line.contains(&fmt_expected(hm_mem.total_required_bytes)));
    assert!(hm_line.contains(&format!("-ngl {hm_ngl} -ncmoe {hm_ncmoe} -c 4096")));

    let dnf = models_4060
        .iter()
        .find(|m| matches!(m.evaluation.placement, ExecutionPlacement::DoesNotFit))
        .expect("expected DoesNotFit on RTX 4060 8GB");
    let dnf_mem = dnf.evaluation.memory_requirement;
    assert_eq!(
        dnf_mem.weights_bytes + dnf_mem.kv_cache_bytes + dnf_mem.runtime_overhead_bytes,
        dnf_mem.total_required_bytes
    );
    let dnf_line = breakdown_line(&exp_4060, &dnf.name, dnf.exceeds_native_context);
    assert!(dnf_line.contains(&fmt_expected(dnf_mem.weights_bytes)));
    assert!(dnf_line.contains(&fmt_expected(dnf_mem.total_required_bytes)));
    assert!(dnf_line.trim_end().ends_with("  -"));
    assert!(!dnf_line.contains("-ngl"));
    assert!(!dnf_line.contains("-c "));

    // 5. Fast Unified UMA GPU + CPU fallback: verifies UnifiedUmaGpu and PureCpuRam.
    let mut snap_uma_fast = snap_ryzen_5300u_uma();
    snap_uma_fast.hardware.memory.avail_phys_bytes = 12 * GIB;
    snap_uma_fast.hardware.gpus[0].local_budget_bytes = 10 * GIB;
    snap_uma_fast.hardware.gpus[0].compute_class = GpuComputeClass::ModernUmaIgpu;
    snap_uma_fast.gpu_benches[0].vram_bandwidth_gb_s = 70.0;
    snap_uma_fast.gpu_benches[0].fp32_gflops = 4_000.0;
    snap_uma_fast.gpu_benches[0].thermal_stability_ratio = Some(1.0);
    let lpr_uma = evaluate_system_lpr(
        &snap_uma_fast,
        Some(0),
        LprBaseline::for_workload(QuantFormat::Q4_K_M, 4096),
        &cfg,
    );
    let models_uma = reg.evaluate_all(&snap_uma_fast, Some(0), QuantFormat::Q4_K_M, 4096, &cfg);
    let exp_uma = render_terminal_report(
        &opts_explain,
        &snap_uma_fast,
        &lpr_uma,
        &models_uma,
        &cfg,
        false,
    );
    assert_strictly_plain_ascii(&exp_uma);
    let uma_model = models_uma
        .iter()
        .find(|m| m.evaluation.placement == ExecutionPlacement::UnifiedUmaGpu)
        .expect("expected UnifiedUmaGpu on fast UMA fixture");
    let uma_mem = uma_model.evaluation.memory_requirement;
    assert_eq!(
        uma_mem.weights_bytes + uma_mem.kv_cache_bytes + uma_mem.runtime_overhead_bytes,
        uma_mem.total_required_bytes
    );
    let uma_line = breakdown_line(&exp_uma, &uma_model.name, uma_model.exceeds_native_context);
    assert!(uma_line.contains(&fmt_expected(uma_mem.weights_bytes)));
    assert!(uma_line.contains(&fmt_expected(uma_mem.runtime_overhead_bytes)));
    assert!(uma_line.contains(&format!(
        "-ngl {} -c 4096",
        uma_model.evaluation.recommended_ngl.unwrap()
    )));

    let mut snap_cpu = snap_ryzen_5300u_uma();
    snap_cpu.hardware.gpus.clear();
    snap_cpu.gpu_benches.clear();
    let lpr_cpu = evaluate_system_lpr(
        &snap_cpu,
        None,
        LprBaseline::for_workload(QuantFormat::Q4_K_M, 4096),
        &cfg,
    );
    let models_cpu = reg.evaluate_all(&snap_cpu, None, QuantFormat::Q4_K_M, 4096, &cfg);
    let exp_cpu =
        render_terminal_report(&opts_explain, &snap_cpu, &lpr_cpu, &models_cpu, &cfg, false);
    assert_strictly_plain_ascii(&exp_cpu);
    let cpu_model = models_cpu
        .iter()
        .find(|m| m.evaluation.placement == ExecutionPlacement::PureCpuRam)
        .expect("expected PureCpuRam on CPU-only fixture");
    let cpu_mem = cpu_model.evaluation.memory_requirement;
    assert_eq!(
        cpu_mem.weights_bytes + cpu_mem.kv_cache_bytes + cpu_mem.runtime_overhead_bytes,
        cpu_mem.total_required_bytes
    );
    let cpu_line = breakdown_line(&exp_cpu, &cpu_model.name, cpu_model.exceeds_native_context);
    assert!(cpu_line.contains(&fmt_expected(cpu_mem.weights_bytes)));
    assert!(cpu_line.contains(&fmt_expected(cpu_mem.runtime_overhead_bytes)));
    assert!(cpu_line.contains("-ngl 0 -c 4096"));
    assert!(!cpu_line.contains("-nopo"));

    // 6. Verify Q4_0 flags and legacy schema v1.0 JSON deserialization without recommended_ncmoe.
    let opts_q4_kv = CliOptions {
        kv_quant: KvCacheDtype::Q4_0,
        explain: true,
        ..CliOptions::default()
    };
    let lpr_q4_kv = evaluate_system_lpr(
        &snap_4060,
        Some(0),
        LprBaseline::for_workload_with_options(
            opts_q4_kv.quant,
            opts_q4_kv.context_tokens,
            opts_q4_kv.kv_quant,
            opts_q4_kv.effective_prompt_tokens(),
        ),
        &cfg,
    );
    let models_q4_kv = reg.evaluate_all_with_options(
        &snap_4060,
        Some(0),
        opts_q4_kv.quant,
        opts_q4_kv.context_tokens,
        opts_q4_kv.effective_prompt_tokens(),
        opts_q4_kv.kv_quant,
        &cfg,
    );
    let exp_q4_kv = render_terminal_report(
        &opts_q4_kv,
        &snap_4060,
        &lpr_q4_kv,
        &models_q4_kv,
        &cfg,
        false,
    );
    assert_strictly_plain_ascii(&exp_q4_kv);
    assert!(exp_q4_kv.contains("-ctk q4_0 -ctv q4_0"));
    assert!(exp_q4_kv.contains("requires Flash Attention"));

    let payload = CliJsonReport::build(&opts_explain, &snap_4060, &lpr_4060, &models_4060);
    assert_eq!(payload.schema_version, JSON_SCHEMA_VERSION);
    let mut raw_val: serde_json::Value = serde_json::to_value(&payload).unwrap();
    let moe_idx = payload
        .models
        .iter()
        .position(|m| m.evaluation.recommended_ncmoe.is_some())
        .expect("expected serialized recommended_ncmoe on RTX 4060 MoE offload");
    assert!(
        raw_val["models"][moe_idx]["evaluation"]["recommended_ncmoe"]
            .as_u64()
            .is_some()
    );
    let non_moe_idx = payload
        .models
        .iter()
        .position(|m| m.evaluation.recommended_ncmoe.is_none())
        .expect("expected omitted recommended_ncmoe on non-MoE-offload model");
    assert!(
        raw_val["models"][non_moe_idx]["evaluation"]
            .get("recommended_ncmoe")
            .is_none()
    );
    for entry in raw_val["models"].as_array_mut().unwrap() {
        entry["evaluation"]
            .as_object_mut()
            .unwrap()
            .remove("recommended_ncmoe");
    }
    let legacy: CliJsonReport = serde_json::from_value(raw_val).unwrap();
    assert_eq!(legacy.schema_version, "1.0");
    assert!(
        legacy
            .models
            .iter()
            .all(|m| m.evaluation.recommended_ncmoe.is_none())
    );
}

#[test]
fn phase2_tpot_slots_overflow_safety_json_compat_and_explain_polish() {
    use crate::engine::quant::{KvCacheDtype, QuantFormat};
    use crate::engine::roofline::ExecutionPlacement;
    use crate::output::terminal::format_llama_cpp_flags;

    let reg = ModelRegistry::load_embedded().unwrap();
    let cfg = CalibrationConfig::default();
    let snap_4090 = snap_rtx_4090();

    // 1. slots=1 default report omits `slots` in JSON and keeps default header unchanged.
    let opts_1 = CliOptions::default();
    let lpr_1 = evaluate_system_lpr(
        &snap_4090,
        Some(0),
        LprBaseline::for_workload_with_slots(
            opts_1.quant,
            opts_1.context_tokens,
            opts_1.kv_quant,
            opts_1.effective_prompt_tokens(),
            1,
        ),
        &cfg,
    );
    let models_1 = reg.evaluate_all_with_slots(
        &snap_4090,
        Some(0),
        opts_1.quant,
        opts_1.context_tokens,
        opts_1.effective_prompt_tokens(),
        opts_1.kv_quant,
        1,
        &cfg,
    );
    let plain_1 = render_terminal_report(&opts_1, &snap_4090, &lpr_1, &models_1, &cfg, false);
    assert_strictly_plain_ascii(&plain_1);
    assert!(!plain_1.contains(" slots)"));
    assert!(!plain_1.contains("multi-user throughput"));

    let payload_1 = CliJsonReport::build(&opts_1, &snap_4090, &lpr_1, &models_1);
    let raw_1: serde_json::Value = serde_json::to_value(&payload_1).unwrap();
    assert!(raw_1["options"].get("slots").is_none());

    // Legacy JSON missing `slots` and `tpot_ms` deserializes cleanly with slots == 1, tpot_ms == None.
    let mut legacy_val = raw_1;
    for entry in legacy_val["models"].as_array_mut().unwrap() {
        entry["evaluation"]
            .as_object_mut()
            .unwrap()
            .remove("tpot_ms");
    }
    let legacy: CliJsonReport = serde_json::from_value(legacy_val).unwrap();
    assert_eq!(legacy.schema_version, "1.0");
    assert_eq!(legacy.options.slots, 1);
    assert!(legacy.models.iter().all(|m| m.evaluation.tpot_ms.is_none()));

    // 2. slots=4: exact 4x KV for InterleavedSwa (Gemma 3 12B), single-stream Decode/TPOT/Prompt,
    //    `slots` emitted in JSON, `(4 slots)` header + single-stream note + `-c 16384 -np 4` + `-kvu` note.
    let opts_4_default = CliOptions {
        slots: 4,
        ..CliOptions::default()
    };
    let opts_4_explain = CliOptions {
        slots: 4,
        explain: true,
        ..CliOptions::default()
    };
    let lpr_4 = evaluate_system_lpr(
        &snap_4090,
        Some(0),
        LprBaseline::for_workload_with_slots(
            opts_4_explain.quant,
            opts_4_explain.context_tokens,
            opts_4_explain.kv_quant,
            opts_4_explain.effective_prompt_tokens(),
            4,
        ),
        &cfg,
    );
    let models_4 = reg.evaluate_all_with_slots(
        &snap_4090,
        Some(0),
        opts_4_explain.quant,
        opts_4_explain.context_tokens,
        opts_4_explain.effective_prompt_tokens(),
        opts_4_explain.kv_quant,
        4,
        &cfg,
    );
    assert!(lpr_4.primary_path.interactive.p_mem_b < lpr_1.primary_path.interactive.p_mem_b);

    let g1 = models_1
        .iter()
        .find(|m| m.repo_id == "google/gemma-3-12b-it")
        .unwrap();
    let g4 = models_4
        .iter()
        .find(|m| m.repo_id == "google/gemma-3-12b-it")
        .unwrap();
    assert_eq!(
        g4.evaluation.memory_requirement.kv_cache_bytes,
        g1.evaluation.memory_requirement.kv_cache_bytes * 4
    );
    assert_eq!(g4.evaluation.decode_tps, g1.evaluation.decode_tps);
    assert_eq!(g4.evaluation.tpot_ms, g1.evaluation.tpot_ms);
    assert_eq!(
        g4.evaluation.prefill.ttft_seconds,
        g1.evaluation.prefill.ttft_seconds
    );
    assert_eq!(g4.exceeds_native_context, g1.exceeds_native_context);

    let plain_4 =
        render_terminal_report(&opts_4_default, &snap_4090, &lpr_4, &models_4, &cfg, false);
    assert_strictly_plain_ascii(&plain_4);
    assert!(plain_4.contains("(4 slots)"));
    assert!(plain_4.contains("Memory and KV reserve 4 concurrent slots (4096 ctx each)"));
    assert!(plain_4.contains("multi-user throughput not modeled"));

    let exp_4 = render_terminal_report(&opts_4_explain, &snap_4090, &lpr_4, &models_4, &cfg, false);
    assert_strictly_plain_ascii(&exp_4);
    assert!(exp_4.contains("TPOT"));
    assert!(exp_4.contains("-c 16384 -np 4"));
    assert!(exp_4.contains("-kvu/--kv-unified"));
    assert!(exp_4.contains(&format!("{:.1} ms", g4.evaluation.tpot_ms.unwrap())));

    // Verify zero trailing whitespace on EVERY line inside the breakdown table (minor #51 fix).
    let breakdown_section = exp_4
        .split("Memory Breakdown & llama.cpp Inference Flags")
        .nth(1)
        .expect("missing breakdown section");
    for line in breakdown_section.lines() {
        assert_eq!(
            line,
            line.trim_end(),
            "unexpected trailing whitespace in breakdown line: {line:?}"
        );
    }

    // JSON emits `slots: 4` when > 1.
    let payload_4 = CliJsonReport::build(&opts_4_explain, &snap_4090, &lpr_4, &models_4);
    let raw_4: serde_json::Value = serde_json::to_value(&payload_4).unwrap();
    assert_eq!(raw_4["options"]["slots"].as_u64(), Some(4));

    // 3. u64 overflow safety for max context (1_048_576) * slots (4) -> -c 4194304 -np 4.
    let mut huge_ev = g4.evaluation.clone();
    huge_ev.context_tokens = 1_048_576;
    huge_ev.placement = ExecutionPlacement::PureVram;
    huge_ev.recommended_ngl = Some(49);
    huge_ev.recommended_ncmoe = None;
    huge_ev.kv_dtype = KvCacheDtype::Q8_0;
    assert_eq!(
        format_llama_cpp_flags(&huge_ev, 4),
        "-ngl 49 -c 4194304 -np 4 -ctk q8_0 -ctv q8_0"
    );
    // Near-GiB MiB formatting switches smoothly to 1.00 GiB at >= 1023.95 MiB.
    use crate::output::terminal::format_bytes_compact;
    assert_eq!(format_bytes_compact(1_073_741_823), "1.00 GiB");
    assert_eq!(format_bytes_compact(1_073_678_909), "1023.9 MiB");
    assert_eq!(
        format_llama_cpp_flags(&huge_ev, 1),
        "-ngl 49 -c 1048576 -ctk q8_0 -ctv q8_0"
    );
    huge_ev.placement = ExecutionPlacement::DoesNotFit;
    assert_eq!(format_llama_cpp_flags(&huge_ev, 4), "-");

    // 4. Empty-filter --explain --kv-quant q8_0 --slots 4 omits all table-only notes (minor #51 fix).
    let opts_empty = CliOptions {
        quant: QuantFormat::Q4_K_M,
        kv_quant: KvCacheDtype::Q8_0,
        slots: 4,
        explain: true,
        family_filter: Some("nonexistent-xyz".to_owned()),
        ..CliOptions::default()
    };
    let empty_rendered = render_terminal_report(&opts_empty, &snap_4090, &lpr_4, &[], &cfg, false);
    assert_strictly_plain_ascii(&empty_rendered);
    let empty_section = empty_rendered
        .split("Memory Breakdown & llama.cpp Inference Flags")
        .nth(1)
        .expect("missing breakdown header");
    assert!(empty_section.contains("No models matched the active filters."));
    assert!(!empty_section.contains("1 GiB = 1024 MiB"));
    assert!(!empty_section.contains("Flash Attention"));
    assert!(!empty_section.contains("-kvu"));
    assert!(!empty_section.contains("Context Limit:"));
}

#[test]
fn dual_identical_gpus_mark_exactly_one_primary() {
    let reg = ModelRegistry::load_embedded().unwrap();
    let cfg = CalibrationConfig::default();
    let mut snap = snap_rtx_4090();
    let mut second_gpu = snap.hardware.gpus[0].clone();
    second_gpu.id = "luid:00000000:00004091".to_owned();
    second_gpu.adapter_luid = Some((0, 0x4091));
    snap.hardware.gpus.push(second_gpu);

    let mut second_bench = snap.gpu_benches[0].clone();
    second_bench.adapter_id = "luid:00000000:00004091".to_owned();
    second_bench.vram_bandwidth_gb_s = 820.0; // slightly slower than GPU 0
    snap.gpu_benches.push(second_bench);

    let opts = CliOptions {
        all_gpus: true,
        ..CliOptions::default()
    };
    let lpr = evaluate_system_lpr(
        &snap,
        Some(0),
        LprBaseline::for_workload_with_slots(
            opts.quant,
            opts.context_tokens,
            opts.kv_quant,
            opts.effective_prompt_tokens(),
            opts.slots,
        ),
        &cfg,
    );
    assert_eq!(
        lpr.primary_path.adapter_id.as_deref(),
        Some("luid:00000000:00004090")
    );
    let models = reg.evaluate_all(&snap, Some(0), opts.quant, opts.context_tokens, &cfg);
    let rendered = render_terminal_report(&opts, &snap, &lpr, &models, &cfg, false);
    assert_strictly_plain_ascii(&rendered);
    assert_eq!(rendered.matches("[PRIMARY]").count(), 1);
    assert!(rendered.contains("GPU [0] : [PRIMARY] NVIDIA GeForce RTX 4090"));
    assert!(rendered.contains("GPU [1] : [ALT] NVIDIA GeForce RTX 4090"));
}

#[test]
fn long_context_l3_cap_and_explain_disclosures_render_cleanly() {
    let reg = ModelRegistry::load_embedded().expect("embedded registry");
    let cfg = CalibrationConfig::default();

    // 1. Long context (32768) + bypasses_l3_per_array = Some(false) + GPU present
    let mut snap = snap_rtx_4090();
    snap.cpu_bench.bypasses_l3_per_array = Some(false);
    let opts = CliOptions {
        context_tokens: 32_768,
        explain: true,
        no_color: true,
        ..CliOptions::default()
    };
    let lpr = evaluate_system_lpr(
        &snap,
        Some(0),
        LprBaseline::for_workload_with_slots(
            opts.quant,
            opts.context_tokens,
            opts.kv_quant,
            opts.effective_prompt_tokens(),
            opts.slots,
        ),
        &cfg,
    );
    let models = reg.evaluate_all_with_slots(
        &snap,
        Some(0),
        opts.quant,
        opts.context_tokens,
        opts.effective_prompt_tokens(),
        opts.kv_quant,
        opts.slots,
        &cfg,
    );
    let out = render_terminal_report(&opts, &snap, &lpr, &models, &cfg, false);
    assert_strictly_plain_ascii(&out);
    assert!(out.contains("0.32x-3.62x spread across 48 dense GQA models"));
    assert!(out.contains("capped below 4x L3 cache per array"));
    assert!(out.contains("log-log R^2 = 0.54, MAPE = 42.8%"));
    assert!(out.contains("FXC SM 5.1 measures FP32 FMA"));
    assert!(out.contains("+/-15-25%"));

    // 2. CPU-only at default 4096 ctx omits long-context note, L3 warning, and GPU prefill line
    let mut cpu_snap = snap_ryzen_5300u_uma();
    cpu_snap.hardware.gpus.clear();
    cpu_snap.gpu_benches.clear();
    let cpu_opts = CliOptions {
        context_tokens: 4_096,
        explain: true,
        no_color: true,
        ..CliOptions::default()
    };
    let cpu_lpr = evaluate_system_lpr(&cpu_snap, None, LprBaseline::v1_0(), &cfg);
    let cpu_models = reg.evaluate_all(
        &cpu_snap,
        None,
        cpu_opts.quant,
        cpu_opts.context_tokens,
        &cfg,
    );
    let cpu_out = render_terminal_report(&cpu_opts, &cpu_snap, &cpu_lpr, &cpu_models, &cfg, false);
    assert!(!cpu_out.contains("0.32x-3.62x spread across 48 dense GQA models"));
    assert!(!cpu_out.contains("capped below 4x L3 cache per array"));
    assert!(!cpu_out.contains("FXC SM 5.1 measures FP32 FMA"));
    assert!(cpu_out.contains("log-log R^2 = 0.54, MAPE = 42.8%"));

    // 3. Legacy JSON omitting bypasses_l3_per_array still deserializes to None
    let report = CliJsonReport::build(&cpu_opts, &cpu_snap, &cpu_lpr, &cpu_models);
    let mut val = serde_json::to_value(&report).expect("serialize JSON");
    val["benchmarks"]["cpu"]
        .as_object_mut()
        .expect("cpu bench obj")
        .remove("bypasses_l3_per_array");
    let decoded: CliJsonReport = serde_json::from_value(val).expect("deserialize legacy JSON");
    assert_eq!(decoded.schema_version, JSON_SCHEMA_VERSION);
    assert_eq!(decoded.benchmarks.cpu.bypasses_l3_per_array, None);
}

#[test]
fn windows_filtered_family_view_keeps_wddm_warning_and_linux_emits_os_accurate_notes() {
    use crate::engine::roofline::ExecutionPlacement;

    let reg = ModelRegistry::load_embedded().unwrap();
    let cfg = CalibrationConfig::default();

    // 1. Windows discrete RTX 4060 8GB under `--family` filter with `wddm_shared_spill_pool_bytes > 0`
    //    must STILL display the Windows WDDM Shared GPU Memory spill warning.
    let win_snap = snap_rtx_4060_8gb();
    let win_opts = CliOptions {
        family_filter: Some("qwen".to_owned()),
        ..CliOptions::default()
    };
    let win_lpr = evaluate_system_lpr(
        &win_snap,
        Some(0),
        LprBaseline::for_workload(win_opts.quant, win_opts.context_tokens),
        &cfg,
    );
    assert!(win_lpr.memory_accounting.wddm_shared_spill_pool_bytes > 0);
    let win_models: Vec<_> = reg
        .evaluate_all(
            &win_snap,
            Some(0),
            win_opts.quant,
            win_opts.context_tokens,
            &cfg,
        )
        .into_iter()
        .filter(|m| win_opts.matches_model(m))
        .collect();
    assert!(win_models.iter().any(|m| {
        matches!(
            m.evaluation.placement,
            ExecutionPlacement::HybridLayerSplit { .. }
                | ExecutionPlacement::HybridMoeOffload { .. }
        )
    }));
    let win_filtered_out =
        render_terminal_report(&win_opts, &win_snap, &win_lpr, &win_models, &cfg, false);
    assert_strictly_plain_ascii(&win_filtered_out);
    assert!(win_filtered_out.contains("Windows WDDM Shared GPU Memory spill"));

    // 2. Linux discrete GPU (`pci:0000:01:00.0`, shared/non-local == 0, wddm_shared_spill_pool_bytes == 0):
    //    emits non-WDDM hybrid split warning (zero "Windows WDDM" text) and "Vulkan SPIR-V compute"
    //    in `--explain` (zero "DX12 FXC" text).
    let mut linux_snap = snap_rtx_4060_8gb();
    linux_snap.hardware.gpus[0].id = "pci:0000:01:00.0".to_owned();
    linux_snap.hardware.gpus[0].adapter_luid = None;
    linux_snap.hardware.gpus[0].shared_system_memory_bytes = 0;
    linux_snap.hardware.gpus[0].non_local_budget_bytes = 0;
    linux_snap.gpu_benches[0].adapter_id = "pci:0000:01:00.0".to_owned();

    let linux_opts = CliOptions {
        explain: true,
        ..CliOptions::default()
    };
    let linux_lpr = evaluate_system_lpr(
        &linux_snap,
        Some(0),
        LprBaseline::for_workload(linux_opts.quant, linux_opts.context_tokens),
        &cfg,
    );
    assert_eq!(linux_lpr.memory_accounting.wddm_shared_spill_pool_bytes, 0);
    let linux_models = reg.evaluate_all(
        &linux_snap,
        Some(0),
        linux_opts.quant,
        linux_opts.context_tokens,
        &cfg,
    );
    assert!(linux_models.iter().any(|m| {
        matches!(
            m.evaluation.placement,
            ExecutionPlacement::HybridLayerSplit { .. }
                | ExecutionPlacement::HybridMoeOffload { .. }
        ) && !m.evaluation.wddm_spill.silent_wddm_virtualization_likely
    }));

    let linux_out = render_terminal_report(
        &linux_opts,
        &linux_snap,
        &linux_lpr,
        &linux_models,
        &cfg,
        false,
    );
    assert_strictly_plain_ascii(&linux_out);
    assert!(
        linux_out.contains(
            "split across GPU VRAM and host RAM without out-of-memory or host-spill stalls"
        )
    );
    assert!(!linux_out.contains("Windows WDDM"));
    assert!(!linux_out.contains("WDDM"));
    assert!(linux_out.contains("Vulkan SPIR-V compute"));
    assert!(!linux_out.contains("DX12 FXC"));

    // 3. Empty GPU snapshot renders OS-appropriate line.
    let mut empty_gpu_snap = snap_ryzen_5300u_uma();
    empty_gpu_snap.hardware.gpus.clear();
    empty_gpu_snap.gpu_benches.clear();
    let empty_opts = CliOptions::default();
    let empty_lpr = evaluate_system_lpr(
        &empty_gpu_snap,
        None,
        LprBaseline::for_workload(empty_opts.quant, empty_opts.context_tokens),
        &cfg,
    );
    let empty_models = reg.evaluate_all(
        &empty_gpu_snap,
        None,
        empty_opts.quant,
        empty_opts.context_tokens,
        &cfg,
    );
    let empty_out = render_terminal_report(
        &empty_opts,
        &empty_gpu_snap,
        &empty_lpr,
        &empty_models,
        &cfg,
        false,
    );
    assert_strictly_plain_ascii(&empty_out);
    if !cfg!(feature = "gpu") {
        assert!(empty_out.contains("None (CPU-only build without GPU backend)"));
        assert!(!empty_out.contains("WARP"));
    } else if cfg!(target_os = "windows") {
        assert!(empty_out.contains("WARP/software adapters excluded"));
    } else {
        assert!(empty_out.contains("software/headless Vulkan adapters excluded"));
        assert!(!empty_out.contains("WARP"));
    }
}
