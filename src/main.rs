//! `which-model-ai` CLI entry point: live hardware discovery, STREAM + SIMD/DX12 micro-benchmarks,
//! LPR v1.0 Roofline rating, 70-model compatibility matrix, and plain-English terminal or JSON output.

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

    #[cfg(target_os = "windows")]
    {
        use which_model_ai::platform::windows::WindowsPlatform;

        let platform = WindowsPlatform::new();
        let hardware = match platform.probe_system() {
            Ok(hw) => hw,
            Err(e) => {
                eprintln!("Error probing hardware: {e}");
                std::process::exit(1);
            }
        };

        let selected_gpu_idx = match opts.device {
            DeviceSelection::CpuOnly => None,
            DeviceSelection::Auto => hardware.preferred_gpu_index(),
            DeviceSelection::GpuIndex(idx) => {
                if idx >= hardware.gpus.len() {
                    eprintln!(
                        "Error: --device {idx} out of range ({} hardware GPU(s) detected)",
                        hardware.gpus.len()
                    );
                    std::process::exit(2);
                }
                Some(idx)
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
        let mut gpu_fallback_note: Option<String> = None;
        if let Some(gpu_idx) = selected_gpu_idx {
            let gpu_cfg = GpuBenchConfig::for_mode(opts.mode);
            let adapter = &hardware.gpus[gpu_idx];
            match platform.benchmark_gpu(adapter, &gpu_cfg) {
                Ok(res) => gpu_benches.push(res),
                Err(e) => {
                    gpu_fallback_note = Some(format!(
                        "GPU benchmark unavailable on '{}' ({e}); degrading cleanly to CPU-only mode.",
                        adapter.name
                    ));
                }
            }
        }

        let eval_gpu_idx = if gpu_benches.is_empty() {
            None
        } else {
            selected_gpu_idx
        };

        let snapshot = SystemBenchmarkSnapshot {
            hardware,
            cpu_bench,
            gpu_benches,
        };
        let cfg = CalibrationConfig::default();
        let prompt_tokens = opts.effective_prompt_tokens();
        let baseline = LprBaseline::for_workload_with_options(
            opts.quant,
            opts.context_tokens,
            opts.kv_quant,
            prompt_tokens,
        );
        let lpr_report = evaluate_system_lpr(&snapshot, eval_gpu_idx, baseline, &cfg);
        let evaluated_models = registry.evaluate_all_with_options(
            &snapshot,
            eval_gpu_idx,
            opts.quant,
            opts.context_tokens,
            prompt_tokens,
            opts.kv_quant,
            &cfg,
        );

        if let Some(note) = &gpu_fallback_note {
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

    #[cfg(not(target_os = "windows"))]
    {
        let _ = (&opts, &registry);
        eprintln!(
            "which-model-ai v{}: live hardware probing currently supports Windows (Phase 2 adds Linux/macOS).",
            env!("CARGO_PKG_VERSION")
        );
        std::process::exit(1);
    }
}
