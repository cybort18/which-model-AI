//! Presentation layer: minimalist plain-English terminal reporting ([`terminal`]) and
//! versioned stable machine-readable JSON output ([`json`]).

pub mod json;
pub mod terminal;

#[cfg(test)]
mod tests {
    use crate::cli::CliOptions;
    use crate::engine::lpr::{LprBaseline, evaluate_system_lpr};
    use crate::engine::roofline::{BYTES_PER_GIB, CalibrationConfig};
    use crate::output::json::{CliJsonReport, JSON_SCHEMA_VERSION};
    use crate::output::terminal::{
        render_terminal_report, select_curated_models, should_use_color,
    };
    use crate::platform::{
        CpuBenchmarkResult, CpuInfo, GpuAdapterInfo, GpuBenchmarkResult, GpuComputeClass,
        GpuMemoryArchitecture, GpuVendor, MemoryInfo, SystemBenchmarkSnapshot, SystemHardwareInfo,
    };
    use crate::registry::ModelRegistry;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    fn assert_strictly_plain_ascii(text: &str) {
        assert!(!text.contains("\x1b["), "unexpected ANSI escape in no-color output");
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
        assert!(!should_use_color(false, true, Some(""), true));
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
        let models_q8 = reg.evaluate_all(&snap_q8, Some(0), opts_q8.quant, opts_q8.context_tokens, &cfg);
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
        let models_mid =
            reg.evaluate_all(&snap_mid, None, opts_q4.quant, opts_q4.context_tokens, &cfg);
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

        let models_f16 =
            reg.evaluate_all_with_options(&snap, Some(0), opts.quant, 4096, 3072, KvCacheDtype::F16, &cfg);
        let models_q8 =
            reg.evaluate_all_with_options(&snap, Some(0), opts.quant, 4096, 3072, KvCacheDtype::Q8_0, &cfg);
        let qwen7_f16 = models_f16.iter().find(|m| m.repo_id == "Qwen/Qwen2.5-7B-Instruct").unwrap();
        let qwen7_q8 = models_q8.iter().find(|m| m.repo_id == "Qwen/Qwen2.5-7B-Instruct").unwrap();
        let ratio = qwen7_q8.evaluation.memory_requirement.kv_cache_bytes as f64
            / qwen7_f16.evaluation.memory_requirement.kv_cache_bytes as f64;
        assert!((ratio - 0.53125).abs() < 1e-3, "expected Q8_0/F16 KV ratio 0.53125, got {ratio}");

        let rendered = render_terminal_report(&opts, &snap, &lpr_q8, &models_q8, &cfg, false);
        assert_strictly_plain_ascii(&rendered);
        assert!(rendered.contains("(KV q8_0)"));
        assert!(rendered.contains("3K Prompt"));
        assert!(rendered.contains("KV: Q8_0 (1.0625 B/elem)"));
        assert!(!rendered.contains("KV: F16 (2.0 B/elem)"));

        // Verify backward-compatible deserialization of schema v1.0 JSON missing `kv_quant`
        let payload = CliJsonReport::build(&opts, &snap, &lpr_q8, &models_q8);
        assert_eq!(payload.options.kv_quant, "q8_0");
        assert_eq!(payload.options.prompt_tokens, 3072);
        let mut raw_val: serde_json::Value = serde_json::to_value(&payload).unwrap();
        raw_val["options"].as_object_mut().unwrap().remove("kv_quant");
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
        let fitted_plain =
            render_terminal_report(&filter_opts, &snap, &lpr, &fitted, &cfg, false);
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
}
