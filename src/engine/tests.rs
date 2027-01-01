//! Comprehensive deterministic unit tests and real-world hardware sanity checks for `src/engine`.

use crate::engine::lpr::{
    Bottleneck, LPR_SPEC_VERSION, LprBaseline, LprReport, LprTier, ModelEvaluation, UxSpeedRating,
    evaluate_model, evaluate_model_for_slots, evaluate_system_lpr, evaluate_tier,
    solve_p_bw_billions, solve_p_comp_billions, solve_p_mem_billions,
    solve_p_mem_billions_for_slots, solve_positive_quadratic,
};
use crate::engine::quant::{KvCacheDtype, QuantFormat};
use crate::engine::roofline::{
    BYTES_PER_DECIMAL_GB, BYTES_PER_GIB, BYTES_PER_MIB, BackendKind, CalibrationConfig,
    ExecutionPlacement, KvCacheSpec, ModelSpec, MoeRoutingSpec, OverheadProfile, RooflineRegime,
    TAU_MAX, TAU_MIN, apply_decode_launch_overhead, assess_wddm_spill_risk, clamp_tau,
    decode_bytes_per_token_f64, decode_flops_per_token, decode_tps_hybrid, decode_tps_moe_offload,
    decode_tps_single_device, effective_cpu_bandwidth_bytes_per_sec,
    effective_cpu_prefill_flops_per_sec, effective_gpu_bandwidth_bytes_per_sec,
    effective_gpu_prefill_flops_per_sec, estimate_memory_requirement,
    estimate_memory_requirement_for_slots, estimate_prefill_hybrid, estimate_prefill_moe_offload,
    estimate_prefill_single_device, max_safe_gpu_layers, min_cpu_moe_layers,
    prefill_memory_bytes_f64, prefill_saturation_tau, prefill_total_flops, resolve_prefill_tau,
};
use crate::platform::{
    CpuBackend, CpuBenchConfig, CpuBenchmarkResult, CpuInfo, GpuAdapterInfo, GpuBackend,
    GpuBenchConfig, GpuBenchmarkResult, GpuComputeClass, GpuMemoryArchitecture, GpuVendor,
    HardwareProbe, MemoryInfo, PlatformError, SystemBenchmarkSnapshot, SystemHardwareInfo,
};
use std::str::FromStr;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

fn approx_eq(actual: f64, expected: f64, rel_tol: f64) -> bool {
    if actual == expected {
        return true;
    }
    let denom = expected.abs().max(1e-12);
    (actual - expected).abs() / denom <= rel_tol
}

// ============================================================================
// Reference Hardware Profile Fixtures (grounded in docs/research_*.md)
// ============================================================================

fn profile_rtx_4090() -> SystemBenchmarkSnapshot {
    let gpu = GpuAdapterInfo {
        id: "luid:4090".to_owned(),
        adapter_luid: None,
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
    };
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
            gpus: vec![gpu],
        },
        cpu_bench: CpuBenchmarkResult {
            ram_bandwidth_gb_s: 72.0, // Dual-channel DDR5-5600 STREAM Triad
            ram_read_bandwidth_gb_s: None,
            fp32_gflops: 1_800.0,
            int8_gops: None,
            thermal_stability_ratio: None,
            threads_used: 16,
            working_set_bytes: 768 * MIB,
            bypasses_l3_per_array: Some(true),
        },
        gpu_benches: vec![GpuBenchmarkResult {
            adapter_id: "luid:4090".to_owned(),
            vram_bandwidth_gb_s: 880.0, // ~87% of 1,008 GB/s GDDR6X peak
            fp32_gflops: 78_000.0,      // ~94% of 82.58 TFLOPS FP32 peak
            pcie_h2d_gb_s: Some(26.5),  // PCIe 4.0 x16
            pcie_d2h_gb_s: Some(26.0),
            buffer_size_bytes: 256 * MIB,
            thermal_stability_ratio: Some(1.0),
        }],
    }
}

fn profile_rtx_4060_8gb() -> SystemBenchmarkSnapshot {
    let gpu = GpuAdapterInfo {
        id: "luid:4060".to_owned(),
        adapter_luid: None,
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
    };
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
            gpus: vec![gpu],
        },
        cpu_bench: CpuBenchmarkResult {
            ram_bandwidth_gb_s: 40.0, // Dual-channel DDR4-3200 STREAM Triad
            ram_read_bandwidth_gb_s: None,
            fp32_gflops: 700.0,
            int8_gops: None,
            thermal_stability_ratio: None,
            threads_used: 6,
            working_set_bytes: 384 * MIB,
            bypasses_l3_per_array: Some(true),
        },
        gpu_benches: vec![GpuBenchmarkResult {
            adapter_id: "luid:4060".to_owned(),
            vram_bandwidth_gb_s: 235.0, // ~86% of 272 GB/s GDDR6 peak
            fp32_gflops: 14_200.0,      // ~94% of 15.11 TFLOPS
            pcie_h2d_gb_s: Some(12.8),  // PCIe 4.0 x8!
            pcie_d2h_gb_s: Some(12.6),
            buffer_size_bytes: 192 * MIB,
            thermal_stability_ratio: Some(1.0),
        }],
    }
}

fn profile_rtx_3060_12gb() -> SystemBenchmarkSnapshot {
    let gpu = GpuAdapterInfo {
        id: "luid:3060".to_owned(),
        adapter_luid: None,
        name: "NVIDIA GeForce RTX 3060".to_owned(),
        vendor: GpuVendor::Nvidia,
        vendor_id: 0x10DE,
        device_id: 0x2504,
        memory_arch: GpuMemoryArchitecture::Discrete,
        compute_class: GpuComputeClass::NvidiaTensor,
        dedicated_vram_bytes: 12 * GIB,
        shared_system_memory_bytes: 16 * GIB,
        local_budget_bytes: (11.1 * BYTES_PER_GIB) as u64,
        local_current_usage_bytes: 0,
        non_local_budget_bytes: 16 * GIB,
        is_high_performance_preferred: true,
    };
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
                total_phys_bytes: 32 * GIB,
                avail_phys_bytes: 26 * GIB,
            },
            gpus: vec![gpu],
        },
        cpu_bench: CpuBenchmarkResult {
            ram_bandwidth_gb_s: 42.0,
            ram_read_bandwidth_gb_s: None,
            fp32_gflops: 750.0,
            int8_gops: None,
            thermal_stability_ratio: None,
            threads_used: 6,
            working_set_bytes: 384 * MIB,
            bypasses_l3_per_array: Some(true),
        },
        gpu_benches: vec![GpuBenchmarkResult {
            adapter_id: "luid:3060".to_owned(),
            vram_bandwidth_gb_s: 315.0, // ~87.5% of 360 GB/s GDDR6 peak
            fp32_gflops: 12_000.0,      // ~94% of 12.74 TFLOPS
            pcie_h2d_gb_s: Some(25.5),  // PCIe 4.0 x16
            pcie_d2h_gb_s: Some(25.0),
            buffer_size_bytes: 192 * MIB,
            thermal_stability_ratio: Some(1.0),
        }],
    }
}

/// Exact empirically probed local machine (`docs/research_windows_hw.md` §3.1):
/// AMD Ryzen 3 5300U + Radeon Vega 6 (`0x164C`), 12 GiB Flex-Mode DDR4-3200 (8+4 GiB),
/// 512 MiB BIOS carve-out (`495 MiB` dedicated), `11,597 MiB` OS RAM, `5,723 MiB` `LOCAL.Budget`.
fn profile_ryzen_5300u_vega6_uma() -> SystemBenchmarkSnapshot {
    let gpu = GpuAdapterInfo {
        id: "luid:5300u-vega6".to_owned(),
        adapter_luid: None,
        name: "AMD Radeon(TM) Graphics".to_owned(),
        vendor: GpuVendor::Amd,
        vendor_id: 0x1002,
        device_id: 0x164C,
        memory_arch: GpuMemoryArchitecture::UnifiedUma,
        compute_class: GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::UnifiedUma,
            "AMD Radeon(TM) Graphics",
        ),
        dedicated_vram_bytes: 495 * MIB,
        shared_system_memory_bytes: 5_798 * MIB,
        local_budget_bytes: 5_723 * MIB,
        local_current_usage_bytes: 300 * MIB,
        non_local_budget_bytes: 0,
        is_high_performance_preferred: true,
    };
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
                avail_phys_bytes: 7_500 * MIB,
            },
            gpus: vec![gpu],
        },
        cpu_bench: CpuBenchmarkResult {
            ram_bandwidth_gb_s: 34.0, // Flex-mode DDR4-3200 STREAM Triad in lower 8 GiB
            ram_read_bandwidth_gb_s: None,
            fp32_gflops: 340.0, // 4C Zen 2 AVX2 FP32 FMA (live measured ~335-340 GFLOPS)
            int8_gops: Some(590.0), // 4C Zen 2 AVX2 vpmaddubsw Q4-dot (~87% of 678 GOPS peak)
            thermal_stability_ratio: None,
            threads_used: 4,
            working_set_bytes: 96 * MIB,
            bypasses_l3_per_array: Some(true),
        },
        gpu_benches: vec![GpuBenchmarkResult {
            adapter_id: "luid:5300u-vega6".to_owned(),
            vram_bandwidth_gb_s: 30.0, // UMA GPU STREAM Triad
            fp32_gflops: 1_000.0,      // Vega 6 384 SPs @ ~1.5 GHz (1.15 TFLOPS spec)
            pcie_h2d_gb_s: None,
            pcie_d2h_gb_s: None,
            buffer_size_bytes: 128 * MIB,
            thermal_stability_ratio: Some(1.0),
        }],
    }
}

fn profile_cpu_only_ddr4(dual_channel: bool) -> SystemBenchmarkSnapshot {
    SystemBenchmarkSnapshot {
        hardware: SystemHardwareInfo {
            cpu: CpuInfo {
                brand: if dual_channel {
                    "CPU-Only 6C DDR4-3200 Dual-Channel".to_owned()
                } else {
                    "CPU-Only 6C DDR4-3200 Single-Channel".to_owned()
                },
                physical_cores: 6,
                p_cores: 6,
                e_cores: 0,
                logical_threads: 12,
                l3_cache_bytes: 16 * MIB,
                has_avx2: true,
                has_fma: true,
                has_avx512: false,
                has_vnni: false,
                has_neon: false,
            },
            memory: MemoryInfo {
                total_phys_bytes: 16 * GIB,
                avail_phys_bytes: 12 * GIB,
            },
            gpus: vec![],
        },
        cpu_bench: CpuBenchmarkResult {
            ram_bandwidth_gb_s: if dual_channel { 40.0 } else { 20.0 },
            ram_read_bandwidth_gb_s: None,
            fp32_gflops: 600.0,
            int8_gops: None,
            thermal_stability_ratio: None,
            threads_used: 6,
            working_set_bytes: 192 * MIB,
            bypasses_l3_per_array: Some(true),
        },
        gpu_benches: vec![],
    }
}

// ============================================================================
// Verified ModelSpec Fixtures (from docs/research_models_and_math.md §3.1)
// ============================================================================

fn model_llama31_8b() -> ModelSpec {
    ModelSpec {
        total_params_b: 8.030,
        active_params_b: 8.030,
        num_layers: 32,
        num_attention_heads: 32,
        head_dim: 128,
        kv_spec: KvCacheSpec::StandardGqa {
            num_layers: 32,
            num_kv_heads: 8,
            head_dim: 128,
        },
        vocab_size: 128_256,
        tied_embeddings: false,
        moe_routing: None,
    }
}

fn model_qwen25_14b() -> ModelSpec {
    ModelSpec {
        total_params_b: 14.770,
        active_params_b: 14.770,
        num_layers: 48,
        num_attention_heads: 40,
        head_dim: 128,
        kv_spec: KvCacheSpec::StandardGqa {
            num_layers: 48,
            num_kv_heads: 8,
            head_dim: 128,
        },
        vocab_size: 152_064,
        tied_embeddings: false,
        moe_routing: None,
    }
}

fn model_qwen25_32b() -> ModelSpec {
    ModelSpec {
        total_params_b: 32.764,
        active_params_b: 32.764,
        num_layers: 64,
        num_attention_heads: 40,
        head_dim: 128,
        kv_spec: KvCacheSpec::StandardGqa {
            num_layers: 64,
            num_kv_heads: 8,
            head_dim: 128,
        },
        vocab_size: 152_064,
        tied_embeddings: false,
        moe_routing: None,
    }
}

fn model_qwen3_30b_a3b_moe() -> ModelSpec {
    ModelSpec {
        total_params_b: 30.532,
        active_params_b: 3.3,
        num_layers: 48,
        num_attention_heads: 32,
        head_dim: 128, // explicit head_dim != 2048/32
        kv_spec: KvCacheSpec::StandardGqa {
            num_layers: 48,
            num_kv_heads: 4,
            head_dim: 128,
        },
        vocab_size: 151_936,
        tied_embeddings: false,
        moe_routing: Some(MoeRoutingSpec {
            moe_layers: 48,
            routed_expert_params_b: 28.991,
            active_routed_params_b: 1.812,
        }),
    }
}

// ============================================================================
// 1. Quantization & Bitrate Tests
// ============================================================================

#[test]
fn quant_verified_file_level_and_pure_block_bpw() {
    assert_eq!(QuantFormat::F16.effective_bpw(), 16.01);
    assert_eq!(QuantFormat::Q8_0.effective_bpw(), 8.51);
    assert_eq!(QuantFormat::Q6_K.effective_bpw(), 6.57);
    assert_eq!(QuantFormat::Q4_K_M.effective_bpw(), 4.87);
    assert_eq!(QuantFormat::Q3_K_M.effective_bpw(), 3.96);

    assert_eq!(QuantFormat::F16.pure_block_bpw(), 16.0);
    assert_eq!(QuantFormat::Q8_0.pure_block_bpw(), 8.5);
    assert_eq!(QuantFormat::Q6_K.pure_block_bpw(), 6.5625);
    assert_eq!(QuantFormat::Q4_K_M.pure_block_bpw(), 4.5);
    assert_eq!(QuantFormat::Q3_K_M.pure_block_bpw(), 3.4375);

    // Effective Q4_K_M is +8.22% over pure Q4_K; Q3_K_M is +15.2% over pure Q3_K
    assert!(approx_eq(
        QuantFormat::Q4_K_M.effective_bpw() / QuantFormat::Q4_K_M.pure_block_bpw(),
        1.0822,
        0.002
    ));
    assert!(approx_eq(
        QuantFormat::Q3_K_M.effective_bpw() / QuantFormat::Q3_K_M.pure_block_bpw(),
        1.152,
        0.002
    ));
}

#[test]
fn quant_gguf_sizes_match_verified_hf_repos_within_two_percent() {
    // Verified decimal GB file sizes from docs/research_models_and_math.md §2.2
    let cases = [
        (8.030, QuantFormat::Q4_K_M, 4.92),   // Llama-3.1-8B
        (14.770, QuantFormat::Q4_K_M, 8.99),  // Qwen2.5-14B
        (23.572, QuantFormat::Q4_K_M, 14.33), // Mistral-Small-24B
        (30.532, QuantFormat::Q4_K_M, 18.56), // Qwen3-30B-A3B MoE
        (70.554, QuantFormat::Q4_K_M, 42.52), // Llama-3.3-70B
        (14.770, QuantFormat::Q3_K_M, 7.34),  // Qwen2.5-14B Q3_K_M
    ];
    for (params_b, quant, actual_decimal_gb) in cases {
        let est_decimal_gb = quant.weights_bytes(params_b) as f64 / BYTES_PER_DECIMAL_GB;
        assert!(
            approx_eq(est_decimal_gb, actual_decimal_gb, 0.015),
            "quant={quant} params={params_b}B: estimated={est_decimal_gb:.3} GB vs actual={actual_decimal_gb:.3} GB"
        );
    }

    // Gemma-2-9B (9.242B, 256k tied vocab): actual 5.76 GB Q4_K_M
    let gemma_bytes = QuantFormat::Q4_K_M.weights_bytes_for_vocab(9.242, 256_000, true);
    assert!(approx_eq(
        gemma_bytes as f64 / BYTES_PER_DECIMAL_GB,
        5.76,
        0.01
    ));
}

#[test]
fn quant_parsing_kv_dtypes_and_edge_cases() {
    assert_eq!(
        QuantFormat::from_str("q4_k_m").unwrap(),
        QuantFormat::Q4_K_M
    );
    assert_eq!(QuantFormat::from_str("FP16").unwrap(), QuantFormat::F16);
    assert!(QuantFormat::from_str("Q2_K_BOGUS").is_err());

    assert_eq!(KvCacheDtype::F16.bytes_per_element(), 2.0);
    assert_eq!(KvCacheDtype::Q8_0.bytes_per_element(), 1.0625);
    assert_eq!(KvCacheDtype::Q4_0.bytes_per_element(), 0.5625);

    assert_eq!(QuantFormat::Q4_K_M.weights_bytes(0.0), 0);
    assert_eq!(QuantFormat::Q4_K_M.weights_bytes(-5.0), 0);
    assert_eq!(QuantFormat::Q4_K_M.weights_bytes(f64::NAN), 0);
    assert_eq!(QuantFormat::Q4_K_M.weights_bytes(f64::INFINITY), 0);
    assert_eq!(QuantFormat::F16.weights_bytes(1e30), u64::MAX);
}

// ============================================================================
// 2. KV Cache Architecture Tests (GQA, ISWA, MLA, Canonical LPR Curve)
// ============================================================================

#[test]
fn kv_cache_standard_gqa_and_explicit_head_dim_exact() {
    // Llama-3.1-8B: L=32, H_kv=8, hd=128 -> 512.0 MiB @ 4096 FP16
    let llama8b = KvCacheSpec::StandardGqa {
        num_layers: 32,
        num_kv_heads: 8,
        head_dim: 128,
    };
    assert_eq!(llama8b.kv_cache_bytes(4096, KvCacheDtype::F16), 512 * MIB);
    assert_eq!(llama8b.kv_cache_bytes(0, KvCacheDtype::F16), 0);

    // Qwen2.5-7B: L=28, H_kv=4, hd=128 -> 224.0 MiB @ 4096
    let qwen7b = KvCacheSpec::StandardGqa {
        num_layers: 28,
        num_kv_heads: 4,
        head_dim: 128,
    };
    assert_eq!(qwen7b.kv_cache_bytes(4096, KvCacheDtype::F16), 224 * MIB);

    // Qwen3-4B: explicit head_dim=128 (NOT 2560/32=80) -> 576.0 MiB @ 4096
    let qwen3_4b = KvCacheSpec::StandardGqa {
        num_layers: 36,
        num_kv_heads: 8,
        head_dim: 128,
    };
    assert_eq!(qwen3_4b.kv_cache_bytes(4096, KvCacheDtype::F16), 576 * MIB);

    // Phi-4: L=40, H_kv=10, hd=128 -> 800.0 MiB @ 4096
    let phi4 = KvCacheSpec::StandardGqa {
        num_layers: 40,
        num_kv_heads: 10,
        head_dim: 128,
    };
    assert_eq!(phi4.kv_cache_bytes(4096, KvCacheDtype::F16), 800 * MIB);

    // Llama-3.3-70B: L=80, H_kv=8, hd=128 -> 1280.0 MiB @ 4096
    let llama70b = KvCacheSpec::StandardGqa {
        num_layers: 80,
        num_kv_heads: 8,
        head_dim: 128,
    };
    assert_eq!(llama70b.kv_cache_bytes(4096, KvCacheDtype::F16), 1280 * MIB);
}

#[test]
fn kv_cache_iswa_gemma3_and_gemma2_exact() {
    // Gemma 3 12B: L=48 (8 global + 40 local), H_kv=8, hd=256, sw=1024
    // @ 4096: 576.0 MiB (vs 1536 MiB full -> 2.67x reduction)
    // @ 32768: 8*32768 + 40*1024 = 303,104 * 8 KiB = 2,368.0 MiB = 2.3125 GiB (vs 12.0 GiB full -> 5.19x reduction)
    let gemma3_12b = KvCacheSpec::gemma3_iswa(48, 8, 256, 1024);
    assert_eq!(
        gemma3_12b.kv_cache_bytes(4096, KvCacheDtype::F16),
        576 * MIB
    );
    assert_eq!(
        gemma3_12b.kv_cache_bytes(32_768, KvCacheDtype::F16),
        2_368 * MIB
    );
    let full_equiv = KvCacheSpec::StandardGqa {
        num_layers: 48,
        num_kv_heads: 8,
        head_dim: 256,
    };
    assert_eq!(
        full_equiv.kv_cache_bytes(4096, KvCacheDtype::F16),
        1536 * MIB
    );

    // Gemma 3 27B: L=62 (10 global + 52 local), H_kv=16, hd=128, sw=1024 -> 736.0 MiB @ 4096
    let gemma3_27b = KvCacheSpec::gemma3_iswa(62, 16, 128, 1024);
    assert_eq!(
        gemma3_27b.kv_cache_bytes(4096, KvCacheDtype::F16),
        736 * MIB
    );

    // Gemma 2 9B: L=42 (21 global + 21 local), H_kv=8, hd=256, sw=4096
    // @ 4096 == 1344 MiB (same as full); @ 8192 == 2016 MiB (25% savings)
    let gemma2_9b = KvCacheSpec::gemma2_iswa(42, 8, 256, 4096);
    assert_eq!(
        gemma2_9b.kv_cache_bytes(4096, KvCacheDtype::F16),
        1_344 * MIB
    );
    assert_eq!(
        gemma2_9b.kv_cache_bytes(8192, KvCacheDtype::F16),
        2_016 * MIB
    );
}

#[test]
fn kv_cache_mla_deepseek_v2_lite_exact() {
    // DeepSeek-V2-Lite: L=27, kv_lora_rank=512, qk_rope_head_dim=64
    // 27 * (512 + 64) * 2 * 4096 = 127,401,984 bytes = 121.5 MiB (7.11x smaller than 864 MiB MHA)
    let deepseek_mla = KvCacheSpec::Mla {
        num_layers: 27,
        kv_lora_rank: 512,
        qk_rope_head_dim: 64,
        qk_nope_head_dim: None,
        v_head_dim: None,
    };
    assert_eq!(
        deepseek_mla.kv_cache_bytes(4096, KvCacheDtype::F16),
        127_401_984
    );
    assert!(approx_eq(
        deepseek_mla.kv_cache_bytes(4096, KvCacheDtype::F16) as f64 / BYTES_PER_MIB,
        121.5,
        1e-9
    ));

    // Uncompressed MLA attention FLOPs use (qk_nope + qk_rope + v_head_dim) when both optional
    // fields are set; falls back to 2 * head_dim when omitted (legacy JSON compatibility).
    let glm47 = ModelSpec {
        total_params_b: 29.943,
        active_params_b: 3.0,
        num_layers: 47,
        num_attention_heads: 20,
        head_dim: 102,
        kv_spec: KvCacheSpec::Mla {
            num_layers: 47,
            kv_lora_rank: 512,
            qk_rope_head_dim: 64,
            qk_nope_head_dim: Some(192),
            v_head_dim: Some(256),
        },
        vocab_size: 154_880,
        tied_embeddings: false,
        moe_routing: None,
    };
    assert_eq!(
        glm47.kv_spec.kv_cache_bytes(4096, KvCacheDtype::F16),
        221_773_824
    );
    let glm_dec_attn = decode_flops_per_token(&glm47, 1024) - 2.0 * 3.0 * 1e9;
    assert!(approx_eq(
        glm_dec_attn,
        2.0 * 47.0 * 1024.0 * 20.0 * 512.0,
        1e-9
    ));
    let glm_pf_attn = prefill_total_flops(&glm47, 1024) - 2.0 * 3.0 * 1e9 * 1024.0;
    assert!(approx_eq(
        glm_pf_attn,
        47.0 * 1024.0 * 1024.0 * 20.0 * 512.0,
        1e-9
    ));

    let r1 = ModelSpec {
        total_params_b: 671.026,
        active_params_b: 37.0,
        num_layers: 61,
        num_attention_heads: 128,
        head_dim: 56,
        kv_spec: KvCacheSpec::Mla {
            num_layers: 61,
            kv_lora_rank: 512,
            qk_rope_head_dim: 64,
            qk_nope_head_dim: Some(128),
            v_head_dim: Some(128),
        },
        vocab_size: 129_280,
        tied_embeddings: false,
        moe_routing: None,
    };
    assert_eq!(
        r1.kv_spec.kv_cache_bytes(4096, KvCacheDtype::F16),
        287_834_112
    );
    let r1_dec_attn = decode_flops_per_token(&r1, 2048) - 2.0 * 37.0 * 1e9;
    assert!(approx_eq(
        r1_dec_attn,
        2.0 * 61.0 * 2048.0 * 128.0 * 320.0,
        1e-9
    ));
    let r1_pf_attn = prefill_total_flops(&r1, 512) - 2.0 * 37.0 * 1e9 * 512.0;
    assert!(approx_eq(
        r1_pf_attn,
        61.0 * 512.0 * 512.0 * 128.0 * 320.0,
        1e-9
    ));

    // Legacy MLA JSON without qk_nope_head_dim / v_head_dim deserializes cleanly and falls back.
    let legacy_mla: KvCacheSpec = serde_json::from_str(
        r#"{"Mla":{"num_layers":61,"kv_lora_rank":512,"qk_rope_head_dim":64}}"#,
    )
    .unwrap();
    let r1_legacy = ModelSpec {
        kv_spec: legacy_mla,
        ..r1
    };
    let legacy_dec_attn = decode_flops_per_token(&r1_legacy, 2048) - 2.0 * 37.0 * 1e9;
    assert!(approx_eq(
        legacy_dec_attn,
        4.0 * 61.0 * 2048.0 * 128.0 * 56.0,
        1e-9
    ));
    let legacy_pf_attn = prefill_total_flops(&r1_legacy, 512) - 2.0 * 37.0 * 1e9 * 512.0;
    assert!(approx_eq(
        legacy_pf_attn,
        2.0 * 61.0 * 512.0 * 512.0 * 128.0 * 56.0,
        1e-9
    ));
}

#[test]
fn kv_cache_canonical_gqa_curve_matches_research_fit() {
    // 40.5 * sqrt(P_B) KiB/tok @ FP16 -> at 8B, 4096 ctx = ~458.1 MiB; at 32B = ~916.1 MiB
    let kv_8b = KvCacheSpec::CanonicalGqaCurve {
        total_params_b: 8.0,
    }
    .kv_cache_bytes(4096, KvCacheDtype::F16) as f64
        / BYTES_PER_MIB;
    assert!(approx_eq(kv_8b, 458.07, 0.002));

    let kv_32b = KvCacheSpec::CanonicalGqaCurve {
        total_params_b: 32.0,
    }
    .kv_cache_bytes(4096, KvCacheDtype::F16) as f64
        / BYTES_PER_MIB;
    assert!(approx_eq(kv_32b, 916.14, 0.002));

    // Q8_0 KV scales cleanly by 1.0625 / 2.0
    let kv_8b_q8 = KvCacheSpec::CanonicalGqaCurve {
        total_params_b: 8.0,
    }
    .kv_cache_bytes(4096, KvCacheDtype::Q8_0) as f64
        / BYTES_PER_MIB;
    assert!(approx_eq(kv_8b_q8, kv_8b * (1.0625 / 2.0), 1e-6));
}

#[test]
fn runtime_overhead_profiles_match_verified_bounds() {
    let cfg = CalibrationConfig::default();

    // Discrete GPU: clamp(0.85 + 0.015 * P_B, 0.90, 1.60) GiB
    assert!(approx_eq(
        cfg.overhead_dgpu.overhead_bytes_f64(1.0) / BYTES_PER_GIB,
        0.90,
        1e-9
    ));
    assert!(approx_eq(
        cfg.overhead_dgpu.overhead_bytes_f64(8.0) / BYTES_PER_GIB,
        0.97,
        1e-9
    ));
    assert!(approx_eq(
        cfg.overhead_dgpu.overhead_bytes_f64(32.0) / BYTES_PER_GIB,
        1.33,
        1e-9
    ));
    assert!(approx_eq(
        cfg.overhead_dgpu.overhead_bytes_f64(70.0) / BYTES_PER_GIB,
        1.60,
        1e-9
    ));

    // iGPU UMA & CPU-only
    assert!(approx_eq(
        cfg.overhead_igpu_uma.overhead_bytes_f64(8.0) / BYTES_PER_GIB,
        0.746,
        1e-9
    ));
    assert!(approx_eq(
        cfg.overhead_cpu.overhead_bytes_f64(8.0) / BYTES_PER_GIB,
        0.53,
        1e-9
    ));
}

// ============================================================================
// 3. UMA Anti-Double-Count & OS-Agnostic Platform Trait Tests
// ============================================================================

#[test]
fn uma_memory_accounting_never_double_counts_vram_and_ram() {
    let snap = profile_ryzen_5300u_vega6_uma();
    let acc = snap.hardware.memory_accounting(Some(0));

    // Exact total physical pool = 11,597 MiB OS RAM + 495 MiB carve-out = 12,092 MiB (~11.81 GiB).
    // NEVER 11,597 + 5,723 = 17,320 MiB!
    assert_eq!(acc.gpu_memory_arch, Some(GpuMemoryArchitecture::UnifiedUma));
    assert_eq!(acc.total_physical_pool_bytes, (11_597 + 495) * MIB);
    assert!(acc.total_physical_pool_bytes < 12 * GIB);
    assert_eq!(acc.wddm_shared_spill_pool_bytes, 0);

    // GPU usable budget = 5,723 - 300 = 5,423 MiB (within combined ceiling ~7,995 MiB)
    assert_eq!(acc.gpu_usable_vram_bytes, (5_723 - 300) * MIB);

    // If host RAM is heavily pressured (e.g., only 2 GiB free), UMA GPU usable budget MUST clamp
    // down to `avail_phys + carveout` instead of over-reporting 5.4 GiB!
    let mut pressured = snap.clone();
    pressured.hardware.memory.avail_phys_bytes = 2_000 * MIB;
    let p_acc = pressured.hardware.memory_accounting(Some(0));
    assert_eq!(p_acc.combined_usable_bytes, (2_000 + 495) * MIB);
    assert_eq!(p_acc.gpu_usable_vram_bytes, (2_000 + 495) * MIB);
}

#[test]
fn discrete_gpu_accounting_excludes_shared_system_memory_from_vram() {
    let snap = profile_rtx_4060_8gb();
    let acc = snap.hardware.memory_accounting(Some(0));

    assert_eq!(acc.gpu_memory_arch, Some(GpuMemoryArchitecture::Discrete));
    // Physical pool = 16 GiB RAM + 8 GiB dedicated VRAM = 24 GiB (strictly excludes 8 GiB shared!)
    assert_eq!(acc.total_physical_pool_bytes, 24 * GIB);
    assert_eq!(acc.gpu_usable_vram_bytes, (7.2 * BYTES_PER_GIB) as u64);
    assert_eq!(acc.wddm_shared_spill_pool_bytes, 8 * GIB);
    // Combined hybrid pool = usable VRAM + usable CPU RAM (still excludes WDDM shared!)
    assert_eq!(
        acc.combined_usable_bytes,
        acc.gpu_usable_vram_bytes + acc.cpu_usable_ram_bytes
    );
}

#[test]
fn os_agnostic_platform_traits_and_vendor_inference() {
    struct MockPlatform;

    impl HardwareProbe for MockPlatform {
        fn probe_cpu(&self) -> Result<CpuInfo, PlatformError> {
            Ok(profile_cpu_only_ddr4(true).hardware.cpu)
        }
        fn probe_memory(&self) -> Result<MemoryInfo, PlatformError> {
            Ok(profile_cpu_only_ddr4(true).hardware.memory)
        }
        fn probe_gpus(&self) -> Result<Vec<GpuAdapterInfo>, PlatformError> {
            Ok(vec![])
        }
    }

    impl CpuBackend for MockPlatform {
        fn benchmark_cpu(
            &self,
            cpu: &CpuInfo,
            _memory: &MemoryInfo,
            config: &CpuBenchConfig,
        ) -> Result<CpuBenchmarkResult, PlatformError> {
            Ok(CpuBenchmarkResult {
                ram_bandwidth_gb_s: 40.0,
                ram_read_bandwidth_gb_s: None,
                fp32_gflops: 600.0,
                int8_gops: None,
                thermal_stability_ratio: None,
                threads_used: cpu.preferred_bench_threads(),
                working_set_bytes: config.min_array_bytes * 3,
                bypasses_l3_per_array: Some(true),
            })
        }
    }

    impl GpuBackend for MockPlatform {
        fn benchmark_gpu(
            &self,
            adapter: &GpuAdapterInfo,
            _config: &GpuBenchConfig,
        ) -> Result<GpuBenchmarkResult, PlatformError> {
            Err(PlatformError::UnsupportedHardware(adapter.name.clone()))
        }
    }

    let mock = MockPlatform;
    let hw = mock.probe_system().unwrap();
    let cpu_bench = mock
        .benchmark_cpu(&hw.cpu, &hw.memory, &CpuBenchConfig::default())
        .unwrap();
    assert_eq!(cpu_bench.threads_used, 6);
    assert_eq!(GpuVendor::from_pci_vendor_id(0x10DE), GpuVendor::Nvidia);
    assert_eq!(GpuVendor::from_pci_vendor_id(0x1002), GpuVendor::Amd);
    assert_eq!(GpuVendor::from_pci_vendor_id(0x8086), GpuVendor::Intel);
    assert_eq!(GpuVendor::from_pci_vendor_id(0x5143), GpuVendor::Qualcomm);
    assert_eq!(
        GpuVendor::from_pci_vendor_id(0x4D4F4351),
        GpuVendor::Qualcomm
    );
    assert_eq!(
        GpuVendor::from_pci_vendor_id(0x4D4F),
        GpuVendor::Unknown(0x4D4F)
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Nvidia,
            GpuMemoryArchitecture::Discrete,
            "NVIDIA GeForce RTX 4090"
        ),
        GpuComputeClass::NvidiaTensor
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Nvidia,
            GpuMemoryArchitecture::Discrete,
            "NVIDIA T400 4GB"
        ),
        GpuComputeClass::LegacyNonMatrix
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Nvidia,
            GpuMemoryArchitecture::Discrete,
            "NVIDIA T600"
        ),
        GpuComputeClass::LegacyNonMatrix
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Nvidia,
            GpuMemoryArchitecture::Discrete,
            "NVIDIA T1000 8GB"
        ),
        GpuComputeClass::LegacyNonMatrix
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Nvidia,
            GpuMemoryArchitecture::Discrete,
            "NVIDIA T4"
        ),
        GpuComputeClass::NvidiaTensor
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Nvidia,
            GpuMemoryArchitecture::Discrete,
            "NVIDIA L4"
        ),
        GpuComputeClass::NvidiaTensor
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Nvidia,
            GpuMemoryArchitecture::Discrete,
            "NVIDIA Tesla V100-SXM2-16GB"
        ),
        GpuComputeClass::NvidiaTensor
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Nvidia,
            GpuMemoryArchitecture::Discrete,
            "NVIDIA L20"
        ),
        GpuComputeClass::NvidiaTensor
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Nvidia,
            GpuMemoryArchitecture::Discrete,
            "NVIDIA TITAN X (Pascal)"
        ),
        GpuComputeClass::LegacyNonMatrix
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Nvidia,
            GpuMemoryArchitecture::Discrete,
            "NVIDIA TITAN V"
        ),
        GpuComputeClass::NvidiaTensor
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Nvidia,
            GpuMemoryArchitecture::Discrete,
            "NVIDIA GeForce 940MX"
        ),
        GpuComputeClass::LegacyNonMatrix
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::Discrete,
            "AMD Radeon RX 7800 XT"
        ),
        GpuComputeClass::AmdRdnaDiscrete
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::Discrete,
            "AMD Radeon AI PRO R9700"
        ),
        GpuComputeClass::AmdRdnaDiscrete
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::Discrete,
            "AMD Radeon RX 5600 XT"
        ),
        GpuComputeClass::LegacyNonMatrix
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::Discrete,
            "AMD Radeon RX 560X"
        ),
        GpuComputeClass::LegacyNonMatrix
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::Discrete,
            "AMD Radeon RX 580X"
        ),
        GpuComputeClass::LegacyNonMatrix
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::Discrete,
            "AMD Radeon VII"
        ),
        GpuComputeClass::LegacyNonMatrix
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::UnifiedUma,
            "AMD Radeon 780M Graphics"
        ),
        GpuComputeClass::ModernUmaIgpu
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::UnifiedUma,
            "AMD Radeon 8040S Graphics"
        ),
        GpuComputeClass::ModernUmaIgpu
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::UnifiedUma,
            "AMD Radeon 860M Graphics"
        ),
        GpuComputeClass::ModernUmaIgpu
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::UnifiedUma,
            "AMD Radeon 840M Graphics"
        ),
        GpuComputeClass::ModernUmaIgpu
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Amd,
            GpuMemoryArchitecture::UnifiedUma,
            "AMD Radeon(TM) Graphics"
        ),
        GpuComputeClass::LegacyNonMatrix
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Intel,
            GpuMemoryArchitecture::UnifiedUma,
            "Intel(R) Arc(TM) 140V GPU"
        ),
        GpuComputeClass::IntelXmx
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Intel,
            GpuMemoryArchitecture::UnifiedUma,
            "Intel(R) Arc(TM) 140T GPU"
        ),
        GpuComputeClass::IntelXmx
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Intel,
            GpuMemoryArchitecture::UnifiedUma,
            "Intel(R) Arc(TM) Graphics"
        ),
        GpuComputeClass::GenericIntegrated
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Intel,
            GpuMemoryArchitecture::Discrete,
            "Intel(R) Arc(TM) B580 Graphics"
        ),
        GpuComputeClass::IntelXmx
    );
    assert_eq!(
        GpuComputeClass::infer(
            GpuVendor::Intel,
            GpuMemoryArchitecture::UnifiedUma,
            "Intel(R) Iris(R) Xe Graphics"
        ),
        GpuComputeClass::LegacyNonMatrix
    );
}

// ============================================================================
// 4. Hybrid `-ngl` Harmonic Mean, MoE Decode, & WDDM Spill Tests
// ============================================================================

#[test]
fn hybrid_offload_obeys_exact_serial_harmonic_mean_from_research_doc() {
    // Reproduces docs/research_models_and_math.md §4.3 Regime A example verbatim:
    // BW_eff_gpu = 750 GB/s, BW_eff_cpu = 60 GB/s, M_read = 16.0 GB (0 KV), T_sync = 0:
    // alpha=1.0 -> 46.875 t/s; alpha=0.8 -> 14.205 t/s; alpha=0.5 -> 6.944 t/s; alpha=0.0 -> 3.75 t/s
    let cfg = CalibrationConfig {
        hybrid_sync_latency_ms: 0.0,
        ..Default::default()
    };

    // Pick P so `weights_bytes_f64(P) == 16.0 * 1e9` exactly at Q4_K_M
    let params_b = 16.0 / QuantFormat::Q4_K_M.effective_bytes_per_param();
    let model = ModelSpec::canonical_dense(params_b);

    let bw_gpu = 750.0 * BYTES_PER_DECIMAL_GB;
    let bw_cpu = 60.0 * BYTES_PER_DECIMAL_GB;
    let c_huge = 1e15; // strictly memory-bandwidth bound

    let tps_100 = decode_tps_hybrid(
        &model,
        QuantFormat::Q4_K_M,
        0,
        KvCacheDtype::F16,
        1.0,
        bw_gpu,
        c_huge,
        bw_cpu,
        c_huge,
        &cfg,
    );
    let tps_80 = decode_tps_hybrid(
        &model,
        QuantFormat::Q4_K_M,
        0,
        KvCacheDtype::F16,
        0.8,
        bw_gpu,
        c_huge,
        bw_cpu,
        c_huge,
        &cfg,
    );
    let tps_50 = decode_tps_hybrid(
        &model,
        QuantFormat::Q4_K_M,
        0,
        KvCacheDtype::F16,
        0.5,
        bw_gpu,
        c_huge,
        bw_cpu,
        c_huge,
        &cfg,
    );
    let tps_0 = decode_tps_hybrid(
        &model,
        QuantFormat::Q4_K_M,
        0,
        KvCacheDtype::F16,
        0.0,
        bw_gpu,
        c_huge,
        bw_cpu,
        c_huge,
        &cfg,
    );

    assert!(approx_eq(tps_100, 46.875, 1e-6));
    assert!(approx_eq(tps_80, 14.204545, 1e-5));
    assert!(approx_eq(tps_50, 6.944444, 1e-5));
    assert!(approx_eq(tps_0, 3.75, 1e-6));

    // Amdahl's Law cliff: 80% GPU offload achieves ~30% of full GPU speed, NOT linear 81.6%!
    let bogus_linear = 0.8 * tps_100 + 0.2 * tps_0;
    assert!(tps_80 < bogus_linear * 0.40);

    // Boundary check WITH nonzero sync latency: alpha=0 and alpha=1 incur ZERO sync penalty
    let default_cfg = CalibrationConfig::default();
    let pure_gpu = decode_tps_single_device(
        &model,
        QuantFormat::Q4_K_M,
        0,
        KvCacheDtype::F16,
        bw_gpu,
        c_huge,
    );
    let hybrid_alpha1 = decode_tps_hybrid(
        &model,
        QuantFormat::Q4_K_M,
        0,
        KvCacheDtype::F16,
        1.0,
        bw_gpu,
        c_huge,
        bw_cpu,
        c_huge,
        &default_cfg,
    );
    assert_eq!(pure_gpu, hybrid_alpha1);
}

#[test]
fn moe_decode_streams_only_active_weights_while_allocating_total_weights() {
    let cfg = CalibrationConfig::default();
    let moe = model_qwen3_30b_a3b_moe();
    assert!(moe.is_moe());

    // Memory requirement allocates ALL 30.532B experts (~18.59 GB weights)
    let mem_req = estimate_memory_requirement(
        &moe,
        QuantFormat::Q4_K_M,
        4096,
        KvCacheDtype::F16,
        BackendKind::DiscreteGpu,
        &cfg,
    );
    assert!(approx_eq(
        mem_req.weights_bytes as f64 / BYTES_PER_DECIMAL_GB,
        18.59,
        0.01
    ));
    assert_eq!(mem_req.kv_cache_bytes, 384 * MIB);

    // Compare decode speed against a dense 30.532B model with identical KV & hardware
    let dense_30b = ModelSpec {
        active_params_b: moe.total_params_b,
        ..moe.clone()
    };
    let bw = 748.0 * BYTES_PER_DECIMAL_GB;
    let comp = 170e12;
    let tps_moe =
        decode_tps_single_device(&moe, QuantFormat::Q4_K_M, 2048, KvCacheDtype::F16, bw, comp);
    let tps_dense = decode_tps_single_device(
        &dense_30b,
        QuantFormat::Q4_K_M,
        2048,
        KvCacheDtype::F16,
        bw,
        comp,
    );

    // Active weights are 3.3B vs 30.532B -> MoE decodes >8x faster!
    assert!(tps_moe > tps_dense * 8.0);
    assert!(tps_moe > 300.0);
}

#[test]
fn wddm_spill_detection_flags_overflow_and_proves_hybrid_beats_spill() {
    let cfg = CalibrationConfig::default();
    let snap = profile_rtx_4060_8gb();
    let qwen14b = model_qwen25_14b();

    let eval = evaluate_model(
        "Qwen/Qwen2.5-14B-Instruct",
        &qwen14b,
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        &snap,
        Some(0),
        &cfg,
    );

    // 14B Q4_K_M (~10.95 GB total) exceeds RTX 4060's 7.2 GiB VRAM -> explicit Hybrid `-ngl k`!
    assert!(matches!(
        eval.placement,
        ExecutionPlacement::HybridLayerSplit {
            gpu_layers,
            total_offloadable_layers: 49
        } if gpu_layers > 20 && gpu_layers < 49
    ));
    assert!(eval.wddm_spill.at_risk);
    assert!(eval.wddm_spill.silent_wddm_virtualization_likely);
    assert_eq!(
        eval.recommended_ngl,
        Some(eval.wddm_spill.recommended_max_ngl)
    );

    let spilled_tps = eval
        .wddm_spill
        .estimated_spilled_tps
        .expect("spilled TPS estimated");
    // Explicit `-ngl` hybrid MUST beat catastrophic WDDM PCIe spill!
    assert!(
        eval.decode_tps > spilled_tps * 2.0,
        "expected hybrid ({:.2} t/s) >> WDDM spill ({:.2} t/s)",
        eval.decode_tps,
        spilled_tps
    );

    // Confirm no spill risk when model fits cleanly (Llama-3.1-8B on RTX 4060 8GB)
    let llama8b = model_llama31_8b();
    let acc = snap.hardware.memory_accounting(Some(0));
    let gpu = &snap.hardware.gpus[0];
    let gpu_bench = &snap.gpu_benches[0];
    let gpu_req = estimate_memory_requirement(
        &llama8b,
        QuantFormat::Q4_K_M,
        4096,
        KvCacheDtype::F16,
        BackendKind::DiscreteGpu,
        &cfg,
    );
    let spill_ok = assess_wddm_spill_risk(
        &llama8b,
        QuantFormat::Q4_K_M,
        2048,
        KvCacheDtype::F16,
        &gpu_req,
        gpu.memory_arch,
        acc.gpu_usable_vram_bytes,
        acc.wddm_shared_spill_pool_bytes,
        effective_gpu_bandwidth_bytes_per_sec(gpu, gpu_bench, &cfg),
        gpu_bench.pcie_unidirectional_gb_s(),
        &cfg,
    );
    assert!(!spill_ok.at_risk);
    assert_eq!(spill_ok.recommended_max_ngl, 33);
}

// ============================================================================
// 5. Roofline TTFT & `tau` Clamping Tests
// ============================================================================

#[test]
fn tau_clamping_strictly_enforces_025_to_100_bounds() {
    assert_eq!(clamp_tau(-10.0), TAU_MIN);
    assert_eq!(clamp_tau(0.0), TAU_MIN);
    assert_eq!(clamp_tau(0.10), TAU_MIN);
    assert_eq!(clamp_tau(f64::NAN), TAU_MIN);
    assert_eq!(clamp_tau(f64::INFINITY), TAU_MIN);
    assert_eq!(clamp_tau(f64::NEG_INFINITY), TAU_MIN);
    assert_eq!(clamp_tau(0.5), 0.5);
    assert_eq!(clamp_tau(1.0), TAU_MAX);
    assert_eq!(clamp_tau(4.5), TAU_MAX);

    assert_eq!(prefill_saturation_tau(1024, 512), 1.0);
    assert_eq!(prefill_saturation_tau(512, 512), 1.0);
    assert_eq!(prefill_saturation_tau(256, 512), 0.5);
    assert_eq!(prefill_saturation_tau(128, 512), 0.25);
    assert_eq!(prefill_saturation_tau(16, 512), 0.25);

    let mut cfg = CalibrationConfig {
        tau_override: Some(99.0),
        ..Default::default()
    };
    assert_eq!(resolve_prefill_tau(64, None, &cfg), 1.0);
    cfg.tau_override = Some(0.01);
    assert_eq!(resolve_prefill_tau(1024, None, &cfg), 0.25);
}

#[test]
fn roofline_ttft_transitions_between_memory_bound_and_compute_bound() {
    let cfg = CalibrationConfig::default();
    let model = model_llama31_8b();
    let bw = 748.0 * BYTES_PER_DECIMAL_GB;
    let comp = 171.6e12; // RTX 4090 effective prefill

    // Long prompt (1024 tokens): strictly compute-bound (tau = 1.0)
    let long_pf = estimate_prefill_single_device(
        &model,
        QuantFormat::Q4_K_M,
        1024,
        KvCacheDtype::F16,
        bw,
        comp,
        Some(1.0),
        &cfg,
    );
    assert_eq!(long_pf.regime, RooflineRegime::ComputeBound);
    assert_eq!(long_pf.tau_applied, 1.0);
    assert!(long_pf.compute_time_seconds > long_pf.memory_time_seconds);
    assert_eq!(long_pf.ttft_seconds, Some(long_pf.compute_time_seconds));

    // Tiny prompt (4 tokens): memory-bandwidth bound (reading 4.89 GB weights > 4 tokens of compute)
    let tiny_pf = estimate_prefill_single_device(
        &model,
        QuantFormat::Q4_K_M,
        4,
        KvCacheDtype::F16,
        bw,
        comp,
        Some(1.0),
        &cfg,
    );
    assert_eq!(tiny_pf.regime, RooflineRegime::MemoryBandwidthBound);
    assert_eq!(tiny_pf.tau_applied, 0.25);
    assert!(tiny_pf.memory_time_seconds > tiny_pf.compute_time_seconds);
    assert_eq!(tiny_pf.ttft_seconds, Some(tiny_pf.memory_time_seconds));

    // Hybrid TTFT boundary checks: alpha=1 matches GPU, alpha=0 matches CPU
    let cpu_bw = 40.0 * BYTES_PER_DECIMAL_GB;
    let cpu_comp = 3.0e12;
    let h_gpu = estimate_prefill_hybrid(
        &model,
        QuantFormat::Q4_K_M,
        1024,
        KvCacheDtype::F16,
        1.0,
        bw,
        comp,
        Some(1.0),
        cpu_bw,
        cpu_comp,
        None,
        &cfg,
    );
    assert_eq!(h_gpu.ttft_seconds, long_pf.ttft_seconds);
}

#[test]
fn cpu_direct_int8_benchmark_overrides_fp32_multiplier() {
    let cfg = CalibrationConfig::default();
    let mut cpu = profile_cpu_only_ddr4(true).cpu_bench;

    assert!(approx_eq(
        effective_cpu_bandwidth_bytes_per_sec(&cpu, &cfg),
        40.0 * BYTES_PER_DECIMAL_GB * 0.80,
        1e-9
    ));

    // Fallback when direct INT8 is absent: fp32 * k_comp_cpu_vs_fp32 (0.85)
    let via_fp32 = effective_cpu_prefill_flops_per_sec(&cpu, &cfg);
    assert!(approx_eq(via_fp32, 600e9 * 0.85, 1e-9));

    // Non-positive or NaN INT8 also falls back cleanly to FP32 * 0.85
    for invalid_int8 in [0.0, -10.0, f64::NAN] {
        cpu.int8_gops = Some(invalid_int8);
        assert!(approx_eq(
            effective_cpu_prefill_flops_per_sec(&cpu, &cfg),
            600e9 * 0.85,
            1e-9
        ));
    }

    // Directly measured VNNI-class INT8 is strictly primary (int8 * eta_comp_cpu_int8 = 0.40)
    cpu.int8_gops = Some(6_000.0);
    let via_int8 = effective_cpu_prefill_flops_per_sec(&cpu, &cfg);
    assert!(approx_eq(via_int8, 6_000e9 * 0.40, 1e-9));

    let rtx = profile_rtx_4090();
    let gpu_prefill =
        effective_gpu_prefill_flops_per_sec(&rtx.hardware.gpus[0], &rtx.gpu_benches[0], &cfg);
    assert!(approx_eq(gpu_prefill, 78_000e9 * 2.2, 1e-9));
}

#[test]
fn cpu_prefill_zen2_non_vnni_uses_direct_int8_not_inflated_fp32() {
    let cfg = CalibrationConfig::default();
    let zen2 = CpuBenchmarkResult {
        ram_bandwidth_gb_s: 26.0,
        ram_read_bandwidth_gb_s: Some(27.0),
        fp32_gflops: 340.0,
        int8_gops: Some(590.0),
        thermal_stability_ratio: Some(0.86),
        threads_used: 4,
        working_set_bytes: 96 * MIB,
        bypasses_l3_per_array: Some(true),
    };

    // Direct INT8 measurement MUST be strictly primary even when int8 * 0.40 < fp32 * 0.85,
    // and must NEVER exceed the physical INT8 dot-product ceiling!
    let eff = effective_cpu_prefill_flops_per_sec(&zen2, &cfg);
    assert!(approx_eq(eff, 590e9 * 0.40, 1e-9));
    assert!(eff < 590e9);
    assert!(eff < 340e9 * cfg.k_comp_for_cpu_fp32());
}

// ============================================================================
// 6. LPR v1.0 Closed-Form Solver Self-Consistency & Monotonicity Tests
// ============================================================================

#[test]
fn lpr_closed_form_solver_satisfies_exact_self_consistency_across_all_profiles() {
    let cfg = CalibrationConfig::default();
    let baseline = LprBaseline::v1_0();
    let profiles = [
        profile_rtx_4090(),
        profile_rtx_4060_8gb(),
        profile_rtx_3060_12gb(),
        profile_ryzen_5300u_vega6_uma(),
        profile_cpu_only_ddr4(false),
        profile_cpu_only_ddr4(true),
    ];

    for snap in &profiles {
        let report = evaluate_system_lpr(snap, None, baseline, &cfg);
        assert_eq!(report.spec_version, LPR_SPEC_VERSION);

        for path in std::iter::once(&report.primary_path).chain(report.alternative_paths.iter()) {
            // Tier monotonicity: Realtime <= Interactive <= Usable
            assert!(path.realtime.max_params_b <= path.interactive.max_params_b + 1e-12);
            assert!(path.interactive.max_params_b <= path.usable.max_params_b + 1e-12);

            let bw = path.effective_bandwidth_gb_s * BYTES_PER_DECIMAL_GB;
            let comp = path.effective_prefill_gflops * BYTES_PER_DECIMAL_GB;

            for rating in [&path.realtime, &path.interactive, &path.usable] {
                let p = rating.max_params_b;
                assert!(p.is_finite() && p > 0.0);
                let threshold = rating.tier.threshold();
                let model = ModelSpec::canonical_dense(p);

                // Constraint 1: Memory fits at P_max
                let req = estimate_memory_requirement(
                    &model,
                    baseline.quant,
                    baseline.context_tokens,
                    baseline.kv_dtype,
                    path.backend,
                    &cfg,
                );
                assert!(
                    req.total_required_bytes <= path.usable_memory_bytes + 4,
                    "memory violation on {}: req={} > usable={}",
                    path.device_name,
                    req.total_required_bytes,
                    path.usable_memory_bytes
                );

                // Constraint 2: Decode TPS >= tier minimum at P_max
                let tps = decode_tps_single_device(
                    &model,
                    baseline.quant,
                    baseline.decode_kv_eval_tokens,
                    baseline.kv_dtype,
                    bw,
                    comp,
                );
                assert!(
                    tps >= threshold.min_decode_tps * (1.0 - 1e-9),
                    "decode TPS violation on {} ({:?}): tps={tps} < min={}",
                    path.device_name,
                    rating.tier,
                    threshold.min_decode_tps
                );

                // Constraint 3: Prefill TTFT <= tier maximum at P_max
                let pf = estimate_prefill_single_device(
                    &model,
                    baseline.quant,
                    baseline.prompt_tokens,
                    baseline.kv_dtype,
                    bw,
                    comp,
                    None,
                    &cfg,
                );
                assert!(
                    pf.ttft_or_inf() <= threshold.max_ttft_seconds * (1.0 + 1e-9),
                    "TTFT violation on {} ({:?}): ttft={} > max={}",
                    path.device_name,
                    rating.tier,
                    pf.ttft_or_inf(),
                    threshold.max_ttft_seconds
                );

                // Tightness check: at P_max * 1.005, the reported primary bottleneck MUST violate!
                let over_model = ModelSpec::canonical_dense(p * 1.005);
                match rating.diagnosis.primary {
                    Bottleneck::MemoryCapacity => {
                        let over_req = estimate_memory_requirement(
                            &over_model,
                            baseline.quant,
                            baseline.context_tokens,
                            baseline.kv_dtype,
                            path.backend,
                            &cfg,
                        );
                        assert!(over_req.total_required_bytes > path.usable_memory_bytes);
                    }
                    Bottleneck::MemoryBandwidth => {
                        let over_tps = decode_tps_single_device(
                            &over_model,
                            baseline.quant,
                            baseline.decode_kv_eval_tokens,
                            baseline.kv_dtype,
                            bw,
                            comp,
                        );
                        assert!(over_tps < threshold.min_decode_tps);
                    }
                    Bottleneck::PrefillCompute => {
                        let over_pf = estimate_prefill_single_device(
                            &over_model,
                            baseline.quant,
                            baseline.prompt_tokens,
                            baseline.kv_dtype,
                            bw,
                            comp,
                            None,
                            &cfg,
                        );
                        assert!(over_pf.ttft_or_inf() > threshold.max_ttft_seconds);
                    }
                    Bottleneck::InsufficientHardware => panic!("unexpected InsufficientHardware"),
                }
            }
        }
    }
}

#[test]
fn solve_p_mem_is_continuous_across_all_three_overhead_segments() {
    let ov = OverheadProfile::DISCRETE_GPU; // p_lo = 3.333B, p_hi = 50.0B
    let quant = QuantFormat::Q4_K_M;

    // Test budgets in Segment 1 (< 3.33B), Segment 2 (3.33B..50B), and Segment 3 (> 50B)
    for usable_gib in [1.5, 2.5, 4.0, 8.0, 24.0, 48.0, 80.0] {
        let usable_bytes = (usable_gib * BYTES_PER_GIB) as u64;
        let p = solve_p_mem_billions(usable_bytes, quant, 4096, KvCacheDtype::F16, ov);
        let model = ModelSpec::canonical_dense(p);
        let req = estimate_memory_requirement(
            &model,
            quant,
            4096,
            KvCacheDtype::F16,
            BackendKind::DiscreteGpu,
            &CalibrationConfig::default(),
        );
        let diff = (req.total_required_bytes as i128 - usable_bytes as i128).abs();
        assert!(
            diff <= 4,
            "usable={usable_gib} GiB, solved P={p:.4}B, req={} vs usable={} (diff={diff} B)",
            req.total_required_bytes,
            usable_bytes
        );
    }
}

// ============================================================================
// 7. Numerical Stability & Degenerate Edge-Case Tests
// ============================================================================

#[test]
fn edge_cases_zero_hardware_nan_inf_and_p_active_gt_p_total() {
    let cfg = CalibrationConfig::default();
    let baseline = LprBaseline::v1_0();

    // P_active > P_total must be clamped cleanly to P_total
    let bad_moe = ModelSpec {
        total_params_b: 7.0,
        active_params_b: 14.0,
        ..model_llama31_8b()
    };
    assert_eq!(bad_moe.effective_active_params_b(), 7.0);
    assert!(!bad_moe.is_moe());

    // Zero memory / zero bandwidth / zero compute
    let zero_mem = evaluate_tier(
        LprTier::Interactive,
        0,
        500e9,
        100e12,
        None,
        BackendKind::DiscreteGpu,
        baseline,
        &cfg,
    );
    assert_eq!(zero_mem.max_params_b, 0.0);
    assert_eq!(zero_mem.diagnosis.primary, Bottleneck::InsufficientHardware);

    let tiny_mem = evaluate_tier(
        LprTier::Interactive,
        512 * MIB, // smaller than 0.90 GiB dGPU overhead floor
        500e9,
        100e12,
        None,
        BackendKind::DiscreteGpu,
        baseline,
        &cfg,
    );
    assert_eq!(tiny_mem.max_params_b, 0.0);

    let zero_bw = evaluate_tier(
        LprTier::Interactive,
        24 * GIB,
        0.0,
        100e12,
        None,
        BackendKind::DiscreteGpu,
        baseline,
        &cfg,
    );
    assert_eq!(zero_bw.max_params_b, 0.0);
    assert_eq!(zero_bw.diagnosis.primary, Bottleneck::InsufficientHardware);

    let zero_comp = evaluate_tier(
        LprTier::Interactive,
        24 * GIB,
        500e9,
        0.0,
        None,
        BackendKind::DiscreteGpu,
        baseline,
        &cfg,
    );
    assert_eq!(zero_comp.max_params_b, 0.0);
    assert_eq!(
        zero_comp.diagnosis.primary,
        Bottleneck::InsufficientHardware
    );

    // NaN / Inf inputs never panic and never produce NaN/Inf outputs
    assert_eq!(solve_positive_quadratic(f64::NAN, 1.0, 1.0), 0.0);
    assert_eq!(solve_positive_quadratic(1.0, f64::NAN, 1.0), 0.0);
    assert_eq!(solve_positive_quadratic(1.0, 1.0, f64::INFINITY), 0.0);
    assert_eq!(
        solve_p_bw_billions(
            f64::NAN,
            f64::INFINITY,
            QuantFormat::Q4_K_M,
            2048,
            KvCacheDtype::F16,
            15.0
        ),
        0.0
    );
    assert_eq!(
        solve_p_comp_billions(
            f64::NAN,
            -10.0,
            1.0,
            QuantFormat::Q4_K_M,
            1024,
            KvCacheDtype::F16,
            512,
            4.0
        ),
        Some(0.0)
    );

    // Context = 0 and Prompt = 0 work cleanly and serialize/deserialize JSON without null/Inf!
    let zero_ctx_baseline = LprBaseline {
        quant: QuantFormat::Q4_K_M,
        context_tokens: 0,
        kv_dtype: KvCacheDtype::F16,
        prompt_tokens: 0,
        decode_kv_eval_tokens: 0,
        slots: 1,
    };
    let snap = profile_rtx_4060_8gb();
    let zero_ctx_report = evaluate_system_lpr(&snap, Some(0), zero_ctx_baseline, &cfg);
    assert!(zero_ctx_report.primary_path.interactive.p_comp_b.is_none());
    assert!(
        zero_ctx_report
            .primary_path
            .interactive
            .max_params_b
            .is_finite()
    );
    assert!(zero_ctx_report.primary_path.interactive.max_params_b > 10.0);

    let json = zero_ctx_report.to_json().expect("serialize JSON");
    let pretty_json = zero_ctx_report
        .to_json_pretty()
        .expect("serialize pretty JSON");
    assert!(pretty_json.contains("\"spec_version\": \"1.0\""));
    let decoded: LprReport = serde_json::from_str(&json).expect("deserialize JSON");
    assert_eq!(decoded, zero_ctx_report);

    // Huge synthetic cluster node (1 TiB RAM, 10 TB/s BW, 10 PFLOPS) stays finite
    let huge = evaluate_tier(
        LprTier::Interactive,
        1024 * GIB,
        10_000.0 * BYTES_PER_DECIMAL_GB,
        10_000e12,
        None,
        BackendKind::DiscreteGpu,
        baseline,
        &cfg,
    );
    assert!(huge.max_params_b.is_finite() && huge.max_params_b > 1_000.0);

    // Unrunnable model evaluation JSON round-trip check (preserves CPU thermal_stability_ratio)
    let mut zero_snap = profile_cpu_only_ddr4(false);
    zero_snap.hardware.memory.avail_phys_bytes = 0;
    zero_snap.cpu_bench.thermal_stability_ratio = Some(0.80);
    let unrunnable = evaluate_model(
        "test/model",
        &model_llama31_8b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        None,
        KvCacheDtype::F16,
        &zero_snap,
        None,
        &cfg,
    );
    assert_eq!(unrunnable.placement, ExecutionPlacement::DoesNotFit);
    assert_eq!(unrunnable.ux_rating, UxSpeedRating::Unrunnable);
    assert!(unrunnable.prefill.ttft_seconds.is_none());
    assert!(approx_eq(unrunnable.prefill.tau_applied, 0.80, 1e-9));
    let eval_json = unrunnable.to_json().unwrap();
    let eval_pretty = unrunnable.to_json_pretty().unwrap();
    assert!(eval_pretty.contains("\"DoesNotFit\""));
    assert_eq!(unrunnable.recommended_ncmoe, None);
    assert_eq!(unrunnable.tpot_ms, None);
    assert!(!eval_json.contains("\"recommended_ncmoe\""));
    assert!(!eval_json.contains("\"tpot_ms\""));
    let eval_back: ModelEvaluation = serde_json::from_str(&eval_json).unwrap();
    assert_eq!(eval_back, unrunnable);
}

// ============================================================================
// 8. End-to-End Sanity Checks on Reference Hardware Profiles
// ============================================================================

#[test]
fn sanity_check_rtx_4090_24gb() {
    let cfg = CalibrationConfig::default();
    let snap = profile_rtx_4090();
    let report = evaluate_system_lpr(&snap, Some(0), LprBaseline::v1_0(), &cfg);

    assert_eq!(report.primary_path.backend, BackendKind::DiscreteGpu);
    // RTX 4090 24GB: VRAM-limited around ~36B across all 3 tiers (BW supports ~40B Realtime!)
    assert!(
        (34.0..=38.0).contains(&report.primary_path.interactive.max_params_b),
        "RTX 4090 Interactive LPR = {:.2}B",
        report.primary_path.interactive.max_params_b
    );
    assert_eq!(
        report.primary_path.interactive.diagnosis.primary,
        Bottleneck::MemoryCapacity
    );

    // Qwen2.5-32B Q4_K_M fits cleanly in VRAM at Realtime (> 30 tok/s, TTFT < 1s)
    let eval_32b = evaluate_model(
        "Qwen/Qwen2.5-32B-Instruct",
        &model_qwen25_32b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        &snap,
        Some(0),
        &cfg,
    );
    assert_eq!(eval_32b.placement, ExecutionPlacement::PureVram);
    assert_eq!(eval_32b.achieved_tier, Some(LprTier::Realtime));
    assert!(eval_32b.decode_tps > 33.0 && eval_32b.decode_tps < 42.0);
    assert!(eval_32b.prefill.ttft_or_inf() < 0.6);

    // Llama-3.1-8B Q4_K_M matches empirical RTX 4090 Q4_K_M ~140–155 tok/s
    let eval_8b = evaluate_model(
        "meta-llama/Llama-3.1-8B-Instruct",
        &model_llama31_8b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        &snap,
        Some(0),
        &cfg,
    );
    assert!(
        (135.0..=160.0).contains(&eval_8b.decode_tps),
        "RTX 4090 Llama-3.1-8B TPS = {:.1}",
        eval_8b.decode_tps
    );
}

#[test]
fn sanity_check_rtx_4060_8gb_and_rtx_3060_12gb() {
    let cfg = CalibrationConfig::default();

    // RTX 4060 8GB: ~10B Interactive (VRAM-limited; fits Llama-3.1-8B Realtime)
    let snap_4060 = profile_rtx_4060_8gb();
    let rep_4060 = evaluate_system_lpr(&snap_4060, Some(0), LprBaseline::v1_0(), &cfg);
    assert!(
        (9.0..=11.0).contains(&rep_4060.primary_path.interactive.max_params_b),
        "RTX 4060 Interactive LPR = {:.2}B",
        rep_4060.primary_path.interactive.max_params_b
    );
    assert_eq!(
        rep_4060.primary_path.interactive.diagnosis.primary,
        Bottleneck::MemoryCapacity
    );

    let eval_4060_8b = evaluate_model(
        "meta-llama/Llama-3.1-8B-Instruct",
        &model_llama31_8b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        &snap_4060,
        Some(0),
        &cfg,
    );
    assert_eq!(eval_4060_8b.placement, ExecutionPlacement::PureVram);
    assert_eq!(eval_4060_8b.achieved_tier, Some(LprTier::Realtime));
    assert!((35.0..=45.0).contains(&eval_4060_8b.decode_tps));

    // RTX 3060 12GB: Bandwidth-limited at Realtime (~14.1B), VRAM-limited at Interactive (~16.5B)
    let snap_3060 = profile_rtx_3060_12gb();
    let rep_3060 = evaluate_system_lpr(&snap_3060, Some(0), LprBaseline::v1_0(), &cfg);
    assert_eq!(
        rep_3060.primary_path.realtime.diagnosis.primary,
        Bottleneck::MemoryBandwidth
    );
    assert_eq!(
        rep_3060.primary_path.interactive.diagnosis.primary,
        Bottleneck::MemoryCapacity
    );
    assert!(
        (13.0..=15.5).contains(&rep_3060.primary_path.realtime.max_params_b),
        "RTX 3060 Realtime LPR = {:.2}B",
        rep_3060.primary_path.realtime.max_params_b
    );
    assert!(
        (15.5..=17.5).contains(&rep_3060.primary_path.interactive.max_params_b),
        "RTX 3060 Interactive LPR = {:.2}B",
        rep_3060.primary_path.interactive.max_params_b
    );

    // Qwen2.5-14B fits cleanly in RTX 3060 12GB PureVram at Interactive tier
    let eval_3060_14b = evaluate_model(
        "Qwen/Qwen2.5-14B-Instruct",
        &model_qwen25_14b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        &snap_3060,
        Some(0),
        &cfg,
    );
    assert_eq!(eval_3060_14b.placement, ExecutionPlacement::PureVram);
    assert_eq!(eval_3060_14b.achieved_tier, Some(LprTier::Interactive));
    assert_eq!(
        max_safe_gpu_layers(
            &model_qwen25_14b(),
            &eval_3060_14b.memory_requirement,
            snap_3060
                .hardware
                .memory_accounting(Some(0))
                .gpu_usable_vram_bytes
        ),
        49
    );
}

#[test]
fn sanity_check_ryzen_3_5300u_vega6_uma() {
    let cfg = CalibrationConfig::default();
    let snap = profile_ryzen_5300u_vega6_uma();
    let report = evaluate_system_lpr(&snap, Some(0), LprBaseline::v1_0(), &cfg);

    // Both UMA iGPU and CPU paths must be evaluated. On a 15W 4C Zen 2 non-VNNI laptop,
    // both Vega 6 (~300 GFLOPS eff prefill) and Zen 2 AVX2 CPU (~236 GFLOPS eff prefill)
    // are prefill-compute bound for 1024-token prompts.
    assert_eq!(report.alternative_paths.len(), 1);
    assert_eq!(report.primary_path.backend, BackendKind::UnifiedUmaGpu);
    assert_eq!(report.alternative_paths[0].backend, BackendKind::CpuOnly);

    let vega_path = &report.primary_path;
    assert_eq!(
        vega_path.interactive.diagnosis.primary,
        Bottleneck::PrefillCompute
    );
    assert!((0.4..=0.8).contains(&vega_path.interactive.max_params_b));
    assert!((1.2..=1.8).contains(&vega_path.usable.max_params_b));

    let cpu_path = &report.alternative_paths[0];
    assert_eq!(
        cpu_path.interactive.diagnosis.primary,
        Bottleneck::PrefillCompute
    );
    assert!((0.4..=0.6).contains(&cpu_path.interactive.max_params_b));
    assert!((1.0..=1.3).contains(&cpu_path.usable.max_params_b));
    assert!(cpu_path.effective_bandwidth_gb_s > vega_path.effective_bandwidth_gb_s);

    // UMA NEVER recommends HybridLayerSplit even when a model exceeds WDDM's ~5.4 GiB GPU budget
    let eval_8b = evaluate_model(
        "meta-llama/Llama-3.1-8B-Instruct",
        &model_llama31_8b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        &snap,
        Some(0),
        &cfg,
    );
    assert!(!matches!(
        eval_8b.placement,
        ExecutionPlacement::HybridLayerSplit { .. }
    ));
    assert_eq!(eval_8b.placement, ExecutionPlacement::PureCpuRam);
    assert!(!eval_8b.wddm_spill.at_risk);
}

#[test]
fn sanity_check_cpu_only_ddr4_single_vs_dual_channel() {
    let cfg = CalibrationConfig::default();
    let single = profile_cpu_only_ddr4(false);
    let dual = profile_cpu_only_ddr4(true);

    let rep_single = evaluate_system_lpr(&single, None, LprBaseline::v1_0(), &cfg);
    let rep_dual = evaluate_system_lpr(&dual, None, LprBaseline::v1_0(), &cfg);

    // On a 6C non-VNNI AVX2 CPU (~510 GFLOPS eff prefill), 1024-tok Interactive TTFT <= 4s is
    // PrefillCompute-bound at ~1.0B, while decode bandwidth limit `p_bw_b` roughly doubles in 2ch!
    assert_eq!(
        rep_single.primary_path.interactive.diagnosis.primary,
        Bottleneck::PrefillCompute
    );
    assert_eq!(
        rep_dual.primary_path.interactive.diagnosis.primary,
        Bottleneck::PrefillCompute
    );
    assert!(
        (0.8..=1.2).contains(&rep_single.primary_path.interactive.max_params_b),
        "6C AVX2 DDR4 1ch Interactive LPR = {:.2}B",
        rep_single.primary_path.interactive.max_params_b
    );
    assert!(
        (1.3..=1.9).contains(&rep_single.primary_path.interactive.p_bw_b),
        "DDR4 1ch Interactive p_bw = {:.2}B",
        rep_single.primary_path.interactive.p_bw_b
    );
    assert!(
        (2.8..=3.8).contains(&rep_dual.primary_path.interactive.p_bw_b),
        "DDR4 2ch Interactive p_bw = {:.2}B",
        rep_dual.primary_path.interactive.p_bw_b
    );
    assert!(
        rep_dual.primary_path.interactive.p_bw_b > rep_single.primary_path.interactive.p_bw_b * 1.9
    );

    // With high-compute AVX-512 VNNI (e.g. 16C workstation, 10 TOPS measured INT8 -> 4.0 TFLOPS
    // eff prefill), Interactive LPR becomes MemoryBandwidth-bound and 2ch roughly doubles LPR!
    let mut vnni_1ch = single.clone();
    let mut vnni_2ch = dual.clone();
    vnni_1ch.cpu_bench.int8_gops = Some(10_000.0);
    vnni_2ch.cpu_bench.int8_gops = Some(10_000.0);
    let rep_vnni_1ch = evaluate_system_lpr(&vnni_1ch, None, LprBaseline::v1_0(), &cfg);
    let rep_vnni_2ch = evaluate_system_lpr(&vnni_2ch, None, LprBaseline::v1_0(), &cfg);
    assert_eq!(
        rep_vnni_1ch.primary_path.interactive.diagnosis.primary,
        Bottleneck::MemoryBandwidth
    );
    assert_eq!(
        rep_vnni_2ch.primary_path.interactive.diagnosis.primary,
        Bottleneck::MemoryBandwidth
    );
    assert!(
        rep_vnni_2ch.primary_path.interactive.max_params_b
            > rep_vnni_1ch.primary_path.interactive.max_params_b * 1.9
    );

    // Llama-3.1-8B Q4_K_M: Dual-channel hits Usable reading speed (~6.2 tok/s); Single-channel is Slow (~3.1 tok/s)
    let eval_1ch = evaluate_model(
        "meta-llama/Llama-3.1-8B-Instruct",
        &model_llama31_8b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        &single,
        None,
        &cfg,
    );
    let eval_2ch = evaluate_model(
        "meta-llama/Llama-3.1-8B-Instruct",
        &model_llama31_8b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        &dual,
        None,
        &cfg,
    );
    assert_eq!(eval_1ch.ux_rating, UxSpeedRating::Slow);
    assert_eq!(eval_2ch.ux_rating, UxSpeedRating::Usable);
    assert!(approx_eq(
        eval_2ch.decode_tps / eval_1ch.decode_tps,
        2.0,
        1e-6
    ));
}

#[test]
fn reference_profiles_lpr_summary_table_deterministic() {
    let cfg = CalibrationConfig::default();
    let baseline = LprBaseline::v1_0();
    let named_profiles = [
        ("RTX 4090 24GB", profile_rtx_4090()),
        ("RTX 4060 8GB", profile_rtx_4060_8gb()),
        ("RTX 3060 12GB", profile_rtx_3060_12gb()),
        (
            "Ryzen 3 5300U (Vega 6 UMA + Zen2 CPU)",
            profile_ryzen_5300u_vega6_uma(),
        ),
        ("CPU-Only DDR4-3200 1ch", profile_cpu_only_ddr4(false)),
        ("CPU-Only DDR4-3200 2ch", profile_cpu_only_ddr4(true)),
    ];
    for (label, snap) in named_profiles {
        let rep = evaluate_system_lpr(&snap, None, baseline, &cfg);
        let p = &rep.primary_path;
        println!(
            "[LPR v1.0] {:<38} | Primary={:<13} ({:<36}) | RT={:5.2}B ({}) | INT={:5.2}B ({}) | US={:5.2}B ({})",
            label,
            format!("{:?}", p.backend),
            p.device_name,
            p.realtime.max_params_b,
            p.realtime.diagnosis.primary,
            p.interactive.max_params_b,
            p.interactive.diagnosis.primary,
            p.usable.max_params_b,
            p.usable.diagnosis.primary,
        );
        for alt in &rep.alternative_paths {
            println!(
                "           {:<38} | Alt    ={:<13} ({:<36}) | RT={:5.2}B ({}) | INT={:5.2}B ({}) | US={:5.2}B ({})",
                "",
                format!("{:?}", alt.backend),
                alt.device_name,
                alt.realtime.max_params_b,
                alt.realtime.diagnosis.primary,
                alt.interactive.max_params_b,
                alt.interactive.diagnosis.primary,
                alt.usable.max_params_b,
                alt.usable.diagnosis.primary,
            );
        }
        assert!(p.interactive.max_params_b > 0.0);
    }
}

// ============================================================================
// 9. Audit Regression Tests (UMA Idle Invariant, Tied Vocab, Edge Cases, ISWA FLOPs)
// ============================================================================

#[test]
fn uma_idle_machine_clamps_cpu_usable_ram_within_combined_ceiling() {
    // Case A: Idle Ryzen 3 5300U (avail == total, 495 MiB carve-out)
    let mut idle_5300u = profile_ryzen_5300u_vega6_uma();
    idle_5300u.hardware.memory.avail_phys_bytes = idle_5300u.hardware.memory.total_phys_bytes;
    let acc_5300u = idle_5300u.hardware.memory_accounting(Some(0));
    assert!(
        acc_5300u.cpu_usable_ram_bytes <= acc_5300u.combined_usable_bytes,
        "cpu_usable ({}) must be <= combined_usable ({})",
        acc_5300u.cpu_usable_ram_bytes,
        acc_5300u.combined_usable_bytes
    );
    assert!(acc_5300u.gpu_usable_vram_bytes <= acc_5300u.combined_usable_bytes);

    // Case B: Idle 16 GiB UMA with 0 dedicated carve-out (e.g., Apple Silicon / Linux UMA)
    let mut idle_zero_carveout = idle_5300u;
    idle_zero_carveout.hardware.memory = MemoryInfo {
        total_phys_bytes: 16 * GIB,
        avail_phys_bytes: 16 * GIB,
    };
    idle_zero_carveout.hardware.gpus[0].dedicated_vram_bytes = 0;
    idle_zero_carveout.hardware.gpus[0].shared_system_memory_bytes = 12 * GIB;
    idle_zero_carveout.hardware.gpus[0].local_budget_bytes = 12 * GIB;
    idle_zero_carveout.hardware.gpus[0].local_current_usage_bytes = 0;
    let acc_zero = idle_zero_carveout.hardware.memory_accounting(Some(0));
    // combined_usable = 0.80 * 16 GiB = 12.8 GiB; cpu_usable MUST NOT be 0.85 * 16 = 13.6 GiB!
    assert_eq!(
        acc_zero.combined_usable_bytes,
        (12.8 * BYTES_PER_GIB) as u64
    );
    assert_eq!(
        acc_zero.cpu_usable_ram_bytes,
        acc_zero.combined_usable_bytes
    );
    assert!(acc_zero.gpu_usable_vram_bytes <= acc_zero.combined_usable_bytes);
}

#[test]
fn roofline_applies_tied_large_vocab_bpw_adjustment_for_gemma2_9b() {
    let cfg = CalibrationConfig::default();
    let gemma2_9b = ModelSpec {
        total_params_b: 9.242,
        active_params_b: 9.242,
        num_layers: 42,
        num_attention_heads: 16,
        head_dim: 256,
        kv_spec: KvCacheSpec::gemma2_iswa(42, 8, 256, 4096),
        vocab_size: 256_000,
        tied_embeddings: true,
        moe_routing: None,
    };

    // Expected Q4_K_M bpw = 4.87 + 0.08 = 4.95 -> 9.242e9 * (4.95 / 8) = 5.7185 GB (actual HF GGUF: 5.76 GB)
    let expected_weights_f64 = 9.242e9 * (4.95 / 8.0);
    let mem_req = estimate_memory_requirement(
        &gemma2_9b,
        QuantFormat::Q4_K_M,
        4096,
        KvCacheDtype::F16,
        BackendKind::DiscreteGpu,
        &cfg,
    );
    assert!(approx_eq(
        mem_req.weights_bytes as f64,
        expected_weights_f64,
        1e-9
    ));

    let decode_b =
        decode_bytes_per_token_f64(&gemma2_9b, QuantFormat::Q4_K_M, 0, KvCacheDtype::F16);
    assert!(approx_eq(decode_b, expected_weights_f64, 1e-9));

    let prefill_b =
        prefill_memory_bytes_f64(&gemma2_9b, QuantFormat::Q4_K_M, 512, KvCacheDtype::F16, 512);
    let kv_512 = gemma2_9b.kv_spec.kv_cache_bytes_f64(512, KvCacheDtype::F16);
    assert!(approx_eq(prefill_b, expected_weights_f64 + kv_512, 1e-9));

    // Q3_K_M also adds +0.08 bpw (3.96 + 0.08 = 4.04)
    let q3_req = estimate_memory_requirement(
        &gemma2_9b,
        QuantFormat::Q3_K_M,
        4096,
        KvCacheDtype::F16,
        BackendKind::DiscreteGpu,
        &cfg,
    );
    assert!(approx_eq(
        q3_req.weights_bytes as f64,
        9.242e9 * (4.04 / 8.0),
        1e-9
    ));
}

#[test]
fn prefill_edge_cases_nonfinite_alpha_zero_params_thermal_cap_and_zero_ubatch() {
    let cfg = CalibrationConfig::default();
    let model = model_llama31_8b();
    let bw = 500e9;
    let comp = 100e12;

    // 3(a): Non-finite `gpu_layer_fraction` in `estimate_prefill_hybrid` returns Unrunnable (matches decode_tps_hybrid)
    for bad_alpha in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let pf = estimate_prefill_hybrid(
            &model,
            QuantFormat::Q4_K_M,
            1024,
            KvCacheDtype::F16,
            bad_alpha,
            bw,
            comp,
            None,
            bw,
            comp,
            None,
            &cfg,
        );
        assert_eq!(pf.regime, RooflineRegime::Unrunnable);
        assert!(pf.ttft_seconds.is_none());
    }

    // 3(b): `prompt_tokens > 0 && effective_active_params_b == 0.0` returns Unrunnable even with zero/nonzero hw
    let zero_model = ModelSpec::canonical_dense(0.0);
    let pf_single = estimate_prefill_single_device(
        &zero_model,
        QuantFormat::Q4_K_M,
        512,
        KvCacheDtype::F16,
        0.0,
        0.0,
        None,
        &cfg,
    );
    assert_eq!(pf_single.regime, RooflineRegime::Unrunnable);
    assert!(pf_single.ttft_seconds.is_none());

    let pf_hybrid = estimate_prefill_hybrid(
        &zero_model,
        QuantFormat::Q4_K_M,
        512,
        KvCacheDtype::F16,
        0.5,
        bw,
        comp,
        None,
        bw,
        comp,
        None,
        &cfg,
    );
    assert_eq!(pf_hybrid.regime, RooflineRegime::Unrunnable);
    assert!(pf_hybrid.ttft_seconds.is_none());

    // `prompt_tokens == 0` still cleanly yields Some(0.0)
    let pf_zero_prompt = estimate_prefill_single_device(
        &model,
        QuantFormat::Q4_K_M,
        0,
        KvCacheDtype::F16,
        bw,
        comp,
        None,
        &cfg,
    );
    assert_eq!(pf_zero_prompt.ttft_seconds, Some(0.0));

    // 3(c): Noisy thermal_stability_ratio > 1.0 MUST NOT inflate short-prompt `tau` above `base_tau`
    assert_eq!(resolve_prefill_tau(256, Some(1.5), &cfg), 0.5);
    assert_eq!(resolve_prefill_tau(256, Some(0.8), &cfg), 0.4);

    // 4: `prefill_ubatch_tokens == 0` consistently means unbounded single batch (`n_ubatches = 1.0`, `tau = 1.0`)
    let mem_single_batch =
        prefill_memory_bytes_f64(&model, QuantFormat::Q4_K_M, 1024, KvCacheDtype::F16, 0);
    let expected_single_batch = QuantFormat::Q4_K_M.weights_bytes_f64(model.total_params_b)
        + model.kv_spec.kv_cache_bytes_f64(1024, KvCacheDtype::F16);
    assert!(approx_eq(mem_single_batch, expected_single_batch, 1e-9));

    let ubatch0_cfg = CalibrationConfig {
        prefill_ubatch_tokens: 0,
        ..Default::default()
    };
    let p_comp_u0 = solve_p_comp_billions(
        10.0 * BYTES_PER_DECIMAL_GB, // memory-limited prefill to exercise n_ubatches!
        1e15,
        1.0,
        QuantFormat::Q4_K_M,
        1024,
        KvCacheDtype::F16,
        0,
        4.0,
    )
    .unwrap();
    let solved_model = ModelSpec::canonical_dense(p_comp_u0);
    let check_pf = estimate_prefill_single_device(
        &solved_model,
        QuantFormat::Q4_K_M,
        1024,
        KvCacheDtype::F16,
        10.0 * BYTES_PER_DECIMAL_GB,
        1e15,
        None,
        &ubatch0_cfg,
    );
    assert!(approx_eq(check_pf.ttft_or_inf(), 4.0, 1e-9));
}

#[test]
fn unbenchmarked_preferred_gpu_falls_back_to_benchmarked_secondary_gpu() {
    let cfg = CalibrationConfig::default();
    let dgpu = profile_rtx_4060_8gb().hardware.gpus[0].clone();
    let mut igpu = profile_ryzen_5300u_vega6_uma().hardware.gpus[0].clone();
    igpu.is_high_performance_preferred = false;
    let igpu_bench = GpuBenchmarkResult {
        adapter_id: igpu.id.clone(),
        vram_bandwidth_gb_s: 90.0, // Modern fast UMA so GPU beats CPU clearly
        fp32_gflops: 4_200.0,
        pcie_h2d_gb_s: None,
        pcie_d2h_gb_s: None,
        buffer_size_bytes: 192 * MIB,
        thermal_stability_ratio: Some(1.0),
    };
    igpu.compute_class = GpuComputeClass::ModernUmaIgpu;

    // Preferred GPU (index 0, dGPU) has NO benchmark entry; secondary GPU (index 1, iGPU) DOES!
    let hybrid_snap = SystemBenchmarkSnapshot {
        hardware: SystemHardwareInfo {
            cpu: profile_cpu_only_ddr4(false).hardware.cpu,
            memory: MemoryInfo {
                total_phys_bytes: 16 * GIB,
                avail_phys_bytes: 12 * GIB,
            },
            gpus: vec![dgpu, igpu.clone()],
        },
        cpu_bench: profile_cpu_only_ddr4(false).cpu_bench,
        gpu_benches: vec![igpu_bench],
    };

    let rep = evaluate_system_lpr(&hybrid_snap, None, LprBaseline::v1_0(), &cfg);
    assert_eq!(rep.primary_path.backend, BackendKind::UnifiedUmaGpu);
    assert_eq!(rep.primary_path.device_name, igpu.name);
    assert_eq!(
        rep.memory_accounting.gpu_memory_arch,
        Some(GpuMemoryArchitecture::UnifiedUma)
    );

    let eval = evaluate_model(
        "meta-llama/Llama-3.2-3B-Instruct",
        &ModelSpec {
            total_params_b: 3.213,
            active_params_b: 3.213,
            num_layers: 28,
            num_attention_heads: 24,
            head_dim: 128,
            kv_spec: KvCacheSpec::StandardGqa {
                num_layers: 28,
                num_kv_heads: 8,
                head_dim: 128,
            },
            vocab_size: 128_256,
            tied_embeddings: true,
            moe_routing: None,
        },
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        &hybrid_snap,
        None,
        &cfg,
    );
    assert_eq!(eval.placement, ExecutionPlacement::UnifiedUmaGpu);
}

#[test]
fn iswa_long_context_attention_flops_bounded_by_sliding_window() {
    // Gemma 3 12B: L=48 (8 global + 40 local), H_q=16, H_kv=8, head_dim=256, sw=1024
    let gemma3_12b_iswa = ModelSpec {
        total_params_b: 11.77,
        active_params_b: 11.77,
        num_layers: 48,
        num_attention_heads: 16,
        head_dim: 256,
        kv_spec: KvCacheSpec::gemma3_iswa(48, 8, 256, 1024),
        vocab_size: 262_208,
        tied_embeddings: true,
        moe_routing: None,
    };
    let gemma3_12b_full = ModelSpec {
        kv_spec: KvCacheSpec::StandardGqa {
            num_layers: 48,
            num_kv_heads: 8,
            head_dim: 256,
        },
        ..gemma3_12b_iswa.clone()
    };

    // At S <= W (1024), ISWA attention FLOPs equal full attention FLOPs identically
    assert_eq!(
        decode_flops_per_token(&gemma3_12b_iswa, 1024),
        decode_flops_per_token(&gemma3_12b_full, 1024)
    );
    assert_eq!(
        prefill_total_flops(&gemma3_12b_iswa, 1024),
        prefill_total_flops(&gemma3_12b_full, 1024)
    );

    // At S = 32,768:
    // Decode attention FLOPs: ISWA uses (8*32768 + 40*1024) vs full (48*32768) -> 5.19x reduction
    let lin_dec = 2.0 * 11.77e9;
    let dec_attn_iswa = decode_flops_per_token(&gemma3_12b_iswa, 32_768) - lin_dec;
    let dec_attn_full = decode_flops_per_token(&gemma3_12b_full, 32_768) - lin_dec;
    let expected_dec_attn_iswa = 4.0 * (8.0 * 32_768.0 + 40.0 * 1_024.0) * 16.0 * 256.0;
    assert!(approx_eq(dec_attn_iswa, expected_dec_attn_iswa, 1e-9));
    assert!(approx_eq(dec_attn_full / dec_attn_iswa, 5.1892, 1e-3));

    // Prefill causal attention FLOPs:
    // ISWA uses 2 * (8*S^2 + 40*(2*S*W - W^2)) * H_q * d_h -> ~4.59x reduction vs full quadratic!
    let s = 32_768.0_f64;
    let w = 1_024.0_f64;
    let lin_pf = 2.0 * 11.77e9 * s;
    let pf_attn_iswa = prefill_total_flops(&gemma3_12b_iswa, 32_768) - lin_pf;
    let pf_attn_full = prefill_total_flops(&gemma3_12b_full, 32_768) - lin_pf;
    let expected_pf_attn_iswa = 2.0 * (8.0 * s * s + 40.0 * (2.0 * s * w - w * w)) * 16.0 * 256.0;
    assert!(approx_eq(pf_attn_iswa, expected_pf_attn_iswa, 1e-9));
    assert!(approx_eq(pf_attn_full / pf_attn_iswa, 4.5885, 1e-3));
}

#[test]
fn calibration_config_partial_json_bom_validation_and_launch_floor() {
    // Partial override with UTF-8 BOM preserves defaults on omitted fields
    let parsed = CalibrationConfig::from_json_str(
        "\u{feff}{\"eta_bw_cpu_simd\": 0.88, \"decode_launch_overhead_ms\": 1.0}",
    )
    .unwrap();
    assert_eq!(parsed.eta_bw_cpu_simd, 0.88);
    assert_eq!(
        parsed.eta_bw_gpu_discrete,
        CalibrationConfig::default().eta_bw_gpu_discrete
    );
    assert_eq!(parsed.decode_launch_overhead_ms, 1.0);

    // Unknown field, out-of-range efficiency, negative latency, inverted overhead bounds fail loudly
    assert!(CalibrationConfig::from_json_str("{\"eta_bw_cpu\": 0.8}").is_err());
    assert!(CalibrationConfig::from_json_str("{\"eta_bw_cpu_simd\": 1.2}").is_err());
    assert!(CalibrationConfig::from_json_str("{\"eta_bw_cpu_simd\": 0.0}").is_err());
    assert!(CalibrationConfig::from_json_str("{\"decode_launch_overhead_ms\": -0.5}").is_err());
    assert!(CalibrationConfig::from_json_str("{\"tau_override\": 0.1}").is_err());
    assert!(
        CalibrationConfig::from_json_str(
            "{\"overhead_cpu\": {\"min_gib\": 2.0, \"max_gib\": 1.0}}"
        )
        .is_err()
    );

    // Verify launch floor math: 100 tok/s (10 ms) + 10 ms launch = 50 tok/s (20 ms)
    assert!(approx_eq(
        apply_decode_launch_overhead(100.0, 0.010),
        50.0,
        1e-9
    ));
    assert_eq!(apply_decode_launch_overhead(100.0, 0.0), 100.0);

    // LPR solver respects launch overhead: if target period (33.3 ms for 30 t/s) <= launch (50 ms), cap is 0
    let strict_cfg = CalibrationConfig {
        decode_launch_overhead_ms: 50.0,
        ..Default::default()
    };
    let tier = evaluate_tier(
        LprTier::Realtime,
        24 * GIB,
        800e9,
        100e12,
        None,
        BackendKind::DiscreteGpu,
        LprBaseline::v1_0(),
        &strict_cfg,
    );
    assert_eq!(tier.p_bw_b, 0.0);
    assert_eq!(tier.max_params_b, 0.0);
    assert!(
        tier.diagnosis
            .summary
            .contains("decode_launch_overhead_ms exceeds tier token period budget"),
        "unexpected summary: {}",
        tier.diagnosis.summary
    );

    // LprBaseline::for_workload keeps decode_kv_eval_tokens >= prompt_tokens for ctx < 2048
    let b_1024 = LprBaseline::for_workload(QuantFormat::Q4_K_M, 1024);
    assert_eq!(b_1024.prompt_tokens, 1024);
    assert_eq!(b_1024.decode_kv_eval_tokens, 1024);
    assert_eq!(b_1024.slots, 1);
}

#[test]
fn hybrid_moe_offload_models_ncmoe_and_beats_uniform_ngl_when_skeleton_fits() {
    let cfg = CalibrationConfig::default();
    let snap = profile_rtx_4060_8gb(); // 8 GiB VRAM, 32+ GiB RAM
    let qwen3_moe = model_qwen3_30b_a3b_moe(); // 30.532B tot, 3.3B act, 28.991B routed, 1.812B act routed

    let gpu_req = estimate_memory_requirement(
        &qwen3_moe,
        QuantFormat::Q4_K_M,
        4096,
        KvCacheDtype::F16,
        BackendKind::DiscreteGpu,
        &cfg,
    );
    let mem = snap.hardware.memory_accounting(Some(0));
    let k = min_cpu_moe_layers(
        &qwen3_moe,
        QuantFormat::Q4_K_M,
        &gpu_req,
        mem.gpu_usable_vram_bytes,
    )
    .expect("non-routed skeleton of Qwen3-30B-A3B fits easily in 8 GiB VRAM");
    assert!(
        k > 0 && k < 48,
        "expected partial -ncmoe K in 1..=47, got {k}"
    );

    let gpu = &snap.hardware.gpus[0];
    let gb = &snap.gpu_benches[0];
    let gpu_bw = effective_gpu_bandwidth_bytes_per_sec(gpu, gb, &cfg);
    let gpu_c = effective_gpu_prefill_flops_per_sec(gpu, gb, &cfg);
    let cpu_bw = effective_cpu_bandwidth_bytes_per_sec(&snap.cpu_bench, &cfg);
    let cpu_c = effective_cpu_prefill_flops_per_sec(&snap.cpu_bench, &cfg);

    let tps_ncmoe = decode_tps_moe_offload(
        &qwen3_moe,
        QuantFormat::Q4_K_M,
        2048,
        KvCacheDtype::F16,
        k,
        gpu_bw,
        gpu_c,
        cpu_bw,
        cpu_c,
        &cfg,
    );
    let pf_ncmoe = estimate_prefill_moe_offload(
        &qwen3_moe,
        QuantFormat::Q4_K_M,
        1024,
        KvCacheDtype::F16,
        k,
        gpu_bw,
        gpu_c,
        gb.thermal_stability_ratio,
        cpu_bw,
        cpu_c,
        snap.cpu_bench.thermal_stability_ratio,
        &cfg,
    );
    assert!(tps_ncmoe > 0.0 && pf_ncmoe.ttft_seconds.unwrap() > 0.0);

    // evaluate_model chooses HybridMoeOffload over uniform HybridLayerSplit (-ngl) because
    // keeping attention/shared/embeddings on GPU leaves fewer active bytes on CPU RAM.
    let eval = evaluate_model(
        "Qwen/Qwen3-30B-A3B",
        &qwen3_moe,
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        &snap,
        Some(0),
        &cfg,
    );
    assert_eq!(
        eval.placement,
        ExecutionPlacement::HybridMoeOffload {
            cpu_moe_layers: k,
            total_moe_layers: 48,
        }
    );
    assert_eq!(eval.placement.recommended_ncmoe(), Some(k));
    assert_eq!(eval.placement.recommended_ngl(49), Some(49));
    assert_eq!(eval.recommended_ncmoe, Some(k));
    assert_eq!(eval.recommended_ngl, Some(49));
    assert!(approx_eq(
        eval.tpot_ms.unwrap(),
        1_000.0 / eval.decode_tps,
        1e-12
    ));

    let json = eval.to_json().unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed["recommended_ncmoe"].as_u64(), Some(u64::from(k)));
    assert!(parsed["tpot_ms"].as_f64().is_some());
    let round_trip: ModelEvaluation = serde_json::from_str(&json).unwrap();
    assert_eq!(round_trip.recommended_ncmoe, Some(k));
    assert!(approx_eq(
        round_trip.tpot_ms.unwrap(),
        eval.tpot_ms.unwrap(),
        1e-12
    ));

    let mut legacy = parsed;
    legacy.as_object_mut().unwrap().remove("recommended_ncmoe");
    legacy.as_object_mut().unwrap().remove("tpot_ms");
    let legacy_decoded: ModelEvaluation = serde_json::from_value(legacy).unwrap();
    assert_eq!(legacy_decoded.recommended_ncmoe, None);
    assert_eq!(legacy_decoded.tpot_ms, None);
}

#[test]
fn tpot_and_slots_scale_memory_only_and_preserve_iswa_and_single_stream_perf() {
    let cfg = CalibrationConfig::default();
    let snap_4090 = profile_rtx_4090();

    // 1. TPOT exactness (1000 / decode_tps) and None on zero bandwidth
    let mut zero_bw_snap = profile_cpu_only_ddr4(false);
    zero_bw_snap.cpu_bench.ram_bandwidth_gb_s = 0.0;
    let zero_bw_eval = evaluate_model(
        "test/zero-bw",
        &model_llama31_8b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        None,
        KvCacheDtype::F16,
        &zero_bw_snap,
        None,
        &cfg,
    );
    assert_eq!(zero_bw_eval.decode_tps, 0.0);
    assert_eq!(zero_bw_eval.tpot_ms, None);
    assert!(!zero_bw_eval.to_json().unwrap().contains("\"tpot_ms\""));

    // Verify exact 30 t/s -> 33.333... ms reciprocal check on a fitting evaluation
    let eval_1 = evaluate_model_for_slots(
        "meta-llama/Llama-3.1-8B-Instruct",
        &model_llama31_8b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        1,
        &snap_4090,
        Some(0),
        &cfg,
    );
    assert!(approx_eq(
        eval_1.tpot_ms.unwrap(),
        1_000.0 / eval_1.decode_tps,
        1e-12
    ));
    assert!(approx_eq(1_000.0 / 30.0, 33.333333333333336, 1e-12));

    // 2. InterleavedSwa (Gemma 3 12B, 48 layers 5:1, sliding_window=1024) at ctx=4096, slots=4:
    // MUST yield exact 4x KV bytes (never multiply ctx before sliding_window min()!).
    let gemma3_12b = ModelSpec {
        total_params_b: 11.77,
        active_params_b: 11.77,
        num_layers: 48,
        num_attention_heads: 16,
        head_dim: 256,
        kv_spec: KvCacheSpec::gemma3_iswa(48, 8, 256, 1024),
        vocab_size: 262_208,
        tied_embeddings: true,
        moe_routing: None,
    };
    let swa_1 = evaluate_model_for_slots(
        "google/gemma-3-12b-it",
        &gemma3_12b,
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        1,
        &snap_4090,
        Some(0),
        &cfg,
    );
    let swa_4 = evaluate_model_for_slots(
        "google/gemma-3-12b-it",
        &gemma3_12b,
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        4,
        &snap_4090,
        Some(0),
        &cfg,
    );
    assert_eq!(
        swa_4.memory_requirement.kv_cache_bytes,
        swa_1.memory_requirement.kv_cache_bytes * 4,
        "ISWA KV must scale by exact 4x, never undercount local sliding-window layers"
    );
    assert_eq!(
        swa_4.memory_requirement.weights_bytes,
        swa_1.memory_requirement.weights_bytes
    );
    assert_eq!(
        swa_4.memory_requirement.runtime_overhead_bytes,
        swa_1.memory_requirement.runtime_overhead_bytes
    );
    assert_eq!(swa_4.decode_tps, swa_1.decode_tps);
    assert_eq!(swa_4.tpot_ms, swa_1.tpot_ms);
    assert_eq!(swa_4.prefill.ttft_seconds, swa_1.prefill.ttft_seconds);

    // 3. solve_p_mem_billions_for_slots self-consistency vs estimate_memory_requirement_for_slots
    let ov = OverheadProfile::DISCRETE_GPU;
    for slots in [1, 4, 16] {
        for usable_gib in [4.0, 12.0, 24.0, 80.0] {
            let usable_bytes = (usable_gib * BYTES_PER_GIB) as u64;
            let p = solve_p_mem_billions_for_slots(
                usable_bytes,
                QuantFormat::Q4_K_M,
                4096,
                KvCacheDtype::F16,
                slots,
                ov,
            );
            let req = estimate_memory_requirement_for_slots(
                &ModelSpec::canonical_dense(p),
                QuantFormat::Q4_K_M,
                4096,
                KvCacheDtype::F16,
                slots,
                BackendKind::DiscreteGpu,
                &cfg,
            );
            let diff = (req.total_required_bytes as i128 - usable_bytes as i128).abs();
            assert!(
                diff <= 4,
                "slots={slots} usable={usable_gib} GiB P={p:.4}B diff={diff} B"
            );
        }
    }

    // 4. HybridLayerSplit & WDDM spill respond to slot-scaled VRAM pressure while single-stream CPU/GPU speeds stay intact
    let snap_4060 = profile_rtx_4060_8gb();
    let llama_s1 = evaluate_model_for_slots(
        "meta-llama/Llama-3.1-8B-Instruct",
        &model_llama31_8b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        1,
        &snap_4060,
        Some(0),
        &cfg,
    );
    let llama_s8 = evaluate_model_for_slots(
        "meta-llama/Llama-3.1-8B-Instruct",
        &model_llama31_8b(),
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        8,
        &snap_4060,
        Some(0),
        &cfg,
    );
    assert_eq!(llama_s1.placement, ExecutionPlacement::PureVram);
    assert!(!llama_s1.wddm_spill.at_risk);
    assert!(matches!(
        llama_s8.placement,
        ExecutionPlacement::HybridLayerSplit { gpu_layers, total_offloadable_layers: 33 }
            if gpu_layers < 33
    ));
    assert!(llama_s8.wddm_spill.at_risk);
    assert_eq!(
        llama_s8.memory_requirement.kv_cache_bytes,
        llama_s1.memory_requirement.kv_cache_bytes * 8
    );

    // 5. HybridMoeOffload shifts -ncmoe upward as slots grow while decode uses single-stream active KV
    let qwen3_moe = model_qwen3_30b_a3b_moe();
    let moe_s1 = evaluate_model_for_slots(
        "Qwen/Qwen3-30B-A3B",
        &qwen3_moe,
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        1,
        &snap_4090,
        Some(0),
        &cfg,
    );
    let moe_s16 = evaluate_model_for_slots(
        "Qwen/Qwen3-30B-A3B",
        &qwen3_moe,
        QuantFormat::Q4_K_M,
        4096,
        1024,
        Some(2048),
        KvCacheDtype::F16,
        16,
        &snap_4090,
        Some(0),
        &cfg,
    );
    assert_eq!(moe_s1.placement, ExecutionPlacement::PureVram);
    assert!(matches!(
        moe_s16.placement,
        ExecutionPlacement::HybridMoeOffload { cpu_moe_layers, total_moe_layers: 48 }
            if cpu_moe_layers > 0
    ));
    assert!(moe_s16.recommended_ncmoe.unwrap() > 0);
    assert!(moe_s16.wddm_spill.at_risk);
    assert_eq!(
        moe_s16.memory_requirement.kv_cache_bytes,
        moe_s1.memory_requirement.kv_cache_bytes * 16
    );
    // Single-stream WDDM spilled TPS uses active 1-request KV, not multiplied by slots
    assert!(moe_s16.decode_tps > 0.0);

    // 6. LprBaseline slots JSON symmetry (omitted at 1, emitted at 4, legacy missing -> 1)
    let base_1_val: serde_json::Value = serde_json::to_value(LprBaseline::v1_0()).unwrap();
    assert!(base_1_val.get("slots").is_none());
    let decoded_base: LprBaseline = serde_json::from_value(base_1_val).unwrap();
    assert_eq!(decoded_base.slots, 1);

    let base_4 =
        LprBaseline::for_workload_with_slots(QuantFormat::Q4_K_M, 4096, KvCacheDtype::F16, 1024, 4);
    let base_4_val: serde_json::Value = serde_json::to_value(base_4).unwrap();
    assert_eq!(base_4_val["slots"].as_u64(), Some(4));

    // 7. LprBaseline::for_workload_with_options(Q, 0, F16, 0) keeps prompt & decode_kv at 0
    let zero_base =
        LprBaseline::for_workload_with_options(QuantFormat::Q4_K_M, 0, KvCacheDtype::F16, 0);
    assert_eq!(zero_base.context_tokens, 0);
    assert_eq!(zero_base.prompt_tokens, 0);
    assert_eq!(zero_base.decode_kv_eval_tokens, 0);
    assert_eq!(zero_base.slots, 1);
}

#[test]
fn evaluate_system_lpr_includes_all_benchmarked_gpus_when_multiple_present() {
    let mut snap = profile_rtx_4060_8gb();
    let dgpu_name = snap.hardware.gpus[0].name.clone();
    let igpu = GpuAdapterInfo {
        id: "igpu-test".to_owned(),
        adapter_luid: None,
        name: "AMD Radeon 780M".to_owned(),
        vendor: GpuVendor::Amd,
        vendor_id: 0x1002,
        device_id: 0x15BF,
        memory_arch: GpuMemoryArchitecture::UnifiedUma,
        compute_class: GpuComputeClass::ModernUmaIgpu,
        dedicated_vram_bytes: 512 * MIB,
        shared_system_memory_bytes: 8 * GIB,
        local_budget_bytes: 6 * GIB,
        local_current_usage_bytes: 0,
        non_local_budget_bytes: 0,
        is_high_performance_preferred: false,
    };
    snap.hardware.gpus.push(igpu);
    snap.gpu_benches.push(GpuBenchmarkResult {
        adapter_id: "igpu-test".to_owned(),
        vram_bandwidth_gb_s: 60.0,
        fp32_gflops: 4500.0,
        pcie_h2d_gb_s: None,
        pcie_d2h_gb_s: None,
        buffer_size_bytes: 192 * MIB,
        thermal_stability_ratio: Some(0.95),
    });

    let rep = evaluate_system_lpr(
        &snap,
        Some(0),
        LprBaseline::v1_0(),
        &CalibrationConfig::default(),
    );
    let all_names: Vec<&str> = std::iter::once(&rep.primary_path)
        .chain(rep.alternative_paths.iter())
        .map(|p| p.device_name.as_str())
        .collect();
    assert_eq!(all_names.len(), 3, "expected dGPU + iGPU + CPU paths");
    assert!(all_names.contains(&dgpu_name.as_str()));
    assert!(all_names.contains(&"AMD Radeon 780M"));
}
