//! `which-model-ai` CLI entry point: live hardware discovery, STREAM + SIMD/DX12/Vulkan
//! micro-benchmarks, LPR v1.0 Roofline rating, 70-model compatibility matrix, and plain-English
//! terminal or JSON output.

use which_model_ai::cli::{CliAction, DeviceSelection, help_text, parse_args, version_text};
use which_model_ai::engine::lpr::{LprBaseline, evaluate_system_lpr};
use which_model_ai::engine::roofline::CalibrationConfig;
use which_model_ai::output::json::CliJsonReport;
use which_model_ai::output::terminal::{render_terminal_report, resolve_stdout_color};
use which_model_ai::platform::{
    CpuBackend, CpuBenchConfig, GpuBackend, GpuBenchConfig, HardwareProbe, SystemBenchmarkSnapshot,
};
use which_model_ai::registry::ModelRegistry;

fn main() {
    let opts = match parse_args() {
        Ok(CliAction::Run(opts)) => opts,
        Ok(CliAction::Help) => {
            print!("{}", help_text());
            return;
        }
        Ok(CliAction::Version) => {
            println!("{}", version_text());
            return;
        }
        Err(err) => {
            eprintln!("Error: {err}");
            eprintln!("Try 'which-model-ai --help' for usage.");
            std::process::exit(2);
        }
    };

    let registry = match ModelRegistry::load_embedded() {
        Ok(reg) => reg,
        Err(e) => {
            eprintln!("Error loading embedded model registry: {e}");
            std::process::exit(1);
        }
    };

    #[cfg(any(target_os = "windows", target_os = "linux"))]
    {
        #[cfg(target_os = "windows")]
        let platform = which_model_ai::platform::windows::WindowsPlatform::new();
        #[cfg(target_os = "linux")]
        let platform = which_model_ai::platform::linux::LinuxPlatform::new();

        let cfg = match &opts.calibration_path {
            Some(path) => match CalibrationConfig::from_json_file(path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("Error: {e}");
                    std::process::exit(2);
                }
            },
            None => CalibrationConfig::default(),
        };

        let hardware = match platform.probe_system() {
            Ok(hw) => hw,
            Err(e) => {
                eprintln!("Error probing hardware: {e}");
                std::process::exit(1);
            }
        };

        let gpu_indices: Vec<usize> = if opts.all_gpus {
            (0..hardware.gpus.len()).collect()
        } else {
            match opts.device {
                DeviceSelection::CpuOnly => Vec::new(),
                DeviceSelection::Auto => hardware.preferred_gpu_index().into_iter().collect(),
                DeviceSelection::GpuIndex(idx) => {
                    if idx >= hardware.gpus.len() {
                        #[cfg(not(feature = "gpu"))]
                        if hardware.gpus.is_empty() {
                            eprintln!(
                                "Error: --device {idx} out of range (0 hardware GPU(s) detected; CPU-only build without gpu feature)"
                            );
                            std::process::exit(2);
                        }
                        eprintln!(
                            "Error: --device {idx} out of range ({} hardware GPU(s) detected)",
                            hardware.gpus.len()
                        );
                        std::process::exit(2);
                    }
                    vec![idx]
                }
            }
        };

        let cpu_cfg = CpuBenchConfig::for_mode(opts.mode);
        let cpu_bench = match platform.benchmark_cpu(&hardware.cpu, &hardware.memory, &cpu_cfg) {
            Ok(res) => res,
            Err(e) => {
                eprintln!("Error running CPU benchmark: {e}");
                std::process::exit(1);
            }
        };

        let mut gpu_benches = Vec::new();
        let mut gpu_fallback_notes: Vec<String> = Vec::new();
        let gpu_cfg = GpuBenchConfig::for_mode(opts.mode);
        for &gpu_idx in &gpu_indices {
            let adapter = &hardware.gpus[gpu_idx];
            match platform.benchmark_gpu(adapter, &gpu_cfg) {
                Ok(res) => gpu_benches.push(res),
                Err(e) => {
                    gpu_fallback_notes.push(format!(
                        "GPU benchmark unavailable on '{}' ({e}); skipping GPU adapter.",
                        adapter.name
                    ));
                }
            }
        }

        let snapshot = SystemBenchmarkSnapshot {
            hardware,
            cpu_bench,
            gpu_benches,
        };
        let eval_gpu_idx = if opts.all_gpus {
            snapshot.preferred_benchmarked_gpu().map(|(i, _, _)| i)
        } else if snapshot.gpu_benches.is_empty() {
            None
        } else {
            gpu_indices.first().copied()
        };
        let prompt_tokens = opts.effective_prompt_tokens();
        let baseline = LprBaseline::for_workload_with_slots(
            opts.quant,
            opts.context_tokens,
            opts.kv_quant,
            prompt_tokens,
            opts.slots,
        );
        let lpr_report = evaluate_system_lpr(&snapshot, eval_gpu_idx, baseline, &cfg);
        let all_models = registry.evaluate_all_with_slots(
            &snapshot,
            eval_gpu_idx,
            opts.quant,
            opts.context_tokens,
            prompt_tokens,
            opts.kv_quant,
            opts.slots,
            &cfg,
        );
        let evaluated_models: Vec<_> = if opts.has_model_filters() {
            all_models
                .into_iter()
                .filter(|m| opts.matches_model(m))
                .collect()
        } else {
            all_models
        };

        for note in &gpu_fallback_notes {
            eprintln!("Note: {note}");
        }

        if opts.json {
            let payload = CliJsonReport::build(&opts, &snapshot, &lpr_report, &evaluated_models);
            match payload.to_json_pretty() {
                Ok(text) => println!("{text}"),
                Err(e) => {
                    eprintln!("Error serializing JSON report: {e}");
                    std::process::exit(1);
                }
            }
            return;
        }

        let use_color = resolve_stdout_color(opts.no_color);
        let rendered = render_terminal_report(
            &opts,
            &snapshot,
            &lpr_report,
            &evaluated_models,
            &cfg,
            use_color,
        );
        print!("{rendered}");
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        let _ = (&opts, &registry);
        eprintln!(
            "which-model-ai v{}: live hardware probing currently supports Windows and Linux x86_64 (macOS backend planned).",
            env!("CARGO_PKG_VERSION")
        );
        std::process::exit(1);
    }
}
