//! Minimalist, high-contrast plain-English terminal report renderer.
//!
//! Design rules:
//! - Zero emojis, zero ASCII art banners, zero marketing fluff.
//! - Enables Windows Virtual Terminal processing (`ENABLE_VIRTUAL_TERMINAL_PROCESSING`) ONLY
//!   when `stdout` is an interactive TTY (no-op returning `true` on non-Windows TTYs); disables
//!   ANSI completely when `--no-color` is passed, `NO_COLOR` is non-empty, or `stdout` is piped.

use crate::cli::{CliOptions, DeviceSelection};
use crate::engine::lpr::{
    Bottleneck, LPR_SPEC_VERSION, LprReport, LprTier, ModelEvaluation, PathLprEvaluation,
};
use crate::engine::quant::KvCacheDtype;
use crate::engine::roofline::{
    BYTES_PER_GIB, BYTES_PER_MIB, BackendKind, CalibrationConfig, ExecutionPlacement,
    resolve_prefill_tau,
};
use crate::platform::{BenchMode, GpuMemoryArchitecture, SystemBenchmarkSnapshot};
use crate::registry::{EvaluatedModel, ModelArchitecture, ModelStatus};
use std::fmt::Write as _;
use std::io::IsTerminal;

/// Canonical anchor repos included in the default curated model table so every hardware class
/// sees representative models from 0.5B through 70.6B across Dense, MoE, ISWA, and MLA families.
pub(crate) const CURATED_ANCHOR_REPOS: &[&str] = &[
    "Qwen/Qwen2.5-0.5B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "google/gemma-3-4b-it",
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-3-12b-it",
    "Qwen/Qwen2.5-14B-Instruct",
    "deepseek-ai/DeepSeek-V2-Lite-Chat",
    "mistralai/Mistral-Small-24B-Instruct-2501",
    "zai-org/GLM-4.7-Flash",
    "Qwen/Qwen3-30B-A3B",
    "Qwen/Qwen2.5-32B-Instruct",
    "meta-llama/Llama-3.3-70B-Instruct",
];

/// Enables Windows console Virtual Terminal escape processing if and only if stdout is a TTY
/// (returns `true` immediately on non-Windows TTYs).
///
/// Returns `true` when stdout is a TTY capable of ANSI escape sequences, and `false` whenever
/// stdout is redirected/piped or VT mode could not be enabled (never panics).
#[must_use]
pub fn enable_windows_vt_if_tty() -> bool {
    if !std::io::stdout().is_terminal() {
        return false;
    }

    #[cfg(target_os = "windows")]
    {
        use windows::Win32::System::Console::{
            CONSOLE_MODE, ENABLE_VIRTUAL_TERMINAL_PROCESSING, GetConsoleMode, GetStdHandle,
            STD_OUTPUT_HANDLE, SetConsoleMode,
        };

        // SAFETY: `GetStdHandle(STD_OUTPUT_HANDLE)` returns a handle owned by the process;
        // `GetConsoleMode` and `SetConsoleMode` fail cleanly with an Err on non-console handles.
        let Ok(handle) = (unsafe { GetStdHandle(STD_OUTPUT_HANDLE) }) else {
            return false;
        };
        let mut mode = CONSOLE_MODE(0);
        if unsafe { GetConsoleMode(handle, &mut mode) }.is_err() {
            return false;
        }
        let desired = mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING;
        if desired == mode {
            return true;
        }
        unsafe { SetConsoleMode(handle, desired) }.is_ok()
    }

    #[cfg(not(target_os = "windows"))]
    {
        true
    }
}

/// Pure color-policy check honoring `--no-color`, `NO_COLOR`, TTY status, and VT availability.
#[must_use]
pub fn should_use_color(
    no_color_flag: bool,
    is_tty: bool,
    no_color_env: Option<&str>,
    vt_enabled: bool,
) -> bool {
    if no_color_flag || !is_tty || !vt_enabled {
        return false;
    }
    no_color_env.is_none_or(str::is_empty)
}

/// Resolves live color enablement for the current process stdout.
#[must_use]
pub fn resolve_stdout_color(no_color_flag: bool) -> bool {
    let no_color_env = std::env::var_os("NO_COLOR");
    let no_color_set = no_color_env.as_deref().is_some_and(|v| !v.is_empty());
    let no_color_str = no_color_env.map(|v| v.to_string_lossy().into_owned());
    let is_tty = std::io::stdout().is_terminal();
    let vt_enabled = if !no_color_flag && !no_color_set && is_tty {
        enable_windows_vt_if_tty()
    } else {
        false
    };
    should_use_color(no_color_flag, is_tty, no_color_str.as_deref(), vt_enabled)
}

#[derive(Clone, Copy)]
struct Style {
    color: bool,
}

impl Style {
    const fn new(color: bool) -> Self {
        Self { color }
    }

    fn paint(self, code: &str, text: &str) -> String {
        if self.color {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_owned()
        }
    }

    fn bold(self, text: &str) -> String {
        self.paint("1", text)
    }

    fn dim(self, text: &str) -> String {
        self.paint("2", text)
    }

    fn cyan_bold(self, text: &str) -> String {
        self.paint("1;36", text)
    }

    fn green(self, text: &str) -> String {
        self.paint("32", text)
    }

    fn green_bold(self, text: &str) -> String {
        self.paint("1;32", text)
    }

    fn yellow(self, text: &str) -> String {
        self.paint("33", text)
    }

    fn red(self, text: &str) -> String {
        self.paint("31", text)
    }

    fn status_badge(self, status: ModelStatus, padded: &str) -> String {
        match status {
            ModelStatus::Realtime => self.green_bold(padded),
            ModelStatus::Interactive => self.green(padded),
            ModelStatus::Usable | ModelStatus::SlowPrompt => self.yellow(padded),
            ModelStatus::Slow => self.red(padded),
            ModelStatus::TooLarge => self.dim(padded),
        }
    }
}

/// Maximum number of `ModelStatus::TooLarge` rows retained in the default curated summary table.
const MAX_CURATED_TOO_LARGE: usize = 2;

/// Selects the curated default model slice plus the count of larger `TooLarge` anchor rows omitted
/// by [`MAX_CURATED_TOO_LARGE`], preserving original registry order.
fn select_curated_models_with_omitted(models: &[EvaluatedModel]) -> (Vec<&EvaluatedModel>, usize) {
    let mut selected_indices: Vec<bool> = vec![false; models.len()];

    for (idx, m) in models.iter().enumerate() {
        if CURATED_ANCHOR_REPOS.contains(&m.repo_id.as_str()) {
            selected_indices[idx] = true;
        }
    }

    // Ensure up to 2 Hybrid (-ngl / -ncmoe) models are always visible when present so offload
    // advice and VRAM spill warnings are never hidden in default output.
    let is_hybrid = |p: ExecutionPlacement| {
        matches!(
            p,
            ExecutionPlacement::HybridLayerSplit { .. }
                | ExecutionPlacement::HybridMoeOffload { .. }
        )
    };
    let mut hybrid_included = models
        .iter()
        .enumerate()
        .filter(|(idx, m)| selected_indices[*idx] && is_hybrid(m.evaluation.placement))
        .count();
    for (idx, m) in models.iter().enumerate() {
        if hybrid_included >= 2 {
            break;
        }
        if !selected_indices[idx] && is_hybrid(m.evaluation.placement) {
            selected_indices[idx] = true;
            hybrid_included += 1;
        }
    }

    // Cap `TooLarge` rows in the default summary to the smallest/nearest entries by required memory
    // so fitting models stay prominent while preserving the immediate next size boundary.
    let mut too_large_selected: Vec<(u64, usize)> = models
        .iter()
        .enumerate()
        .filter_map(|(idx, m)| {
            (selected_indices[idx] && m.status == ModelStatus::TooLarge)
                .then_some((m.evaluation.memory_requirement.total_required_bytes, idx))
        })
        .collect();
    let mut omitted_too_large = 0usize;
    if too_large_selected.len() > MAX_CURATED_TOO_LARGE {
        too_large_selected.sort_unstable();
        for &(_, idx) in &too_large_selected[MAX_CURATED_TOO_LARGE..] {
            selected_indices[idx] = false;
            omitted_too_large += 1;
        }
    }

    let selected = models
        .iter()
        .enumerate()
        .filter_map(|(idx, m)| selected_indices[idx].then_some(m))
        .collect();
    (selected, omitted_too_large)
}

/// Selects the curated default model slice (representative anchor models spanning 0.5B-70B, up to
/// 2 hybrid-offload boundary models, and at most 2 smallest `TooLarge` rows) while preserving
/// original registry order.
#[must_use]
pub fn select_curated_models(models: &[EvaluatedModel]) -> Vec<&EvaluatedModel> {
    select_curated_models_with_omitted(models).0
}

/// Renders the complete plain-English terminal report as a `String`.
#[must_use]
pub fn render_terminal_report(
    opts: &CliOptions,
    snapshot: &SystemBenchmarkSnapshot,
    report: &LprReport,
    models: &[EvaluatedModel],
    config: &CalibrationConfig,
    color: bool,
) -> String {
    let st = Style::new(color);
    let mut out = String::with_capacity(4096);

    let prompt_tokens = report.baseline.prompt_tokens;
    let prompt_label = format_token_count_short(prompt_tokens);
    let mode_label = match opts.mode {
        BenchMode::Quick => "Quick",
        BenchMode::Standard => "Standard",
        BenchMode::Soak => "Soak",
    };

    let slots = report.baseline.slots.max(1);
    let slots_suffix = if slots > 1 {
        format!(" ({slots} slots)")
    } else {
        String::new()
    };

    // 1. Crisp 1-line header
    let kv_suffix = if opts.kv_quant != KvCacheDtype::F16 {
        format!(" (KV {})", opts.kv_quant)
    } else {
        String::new()
    };
    let header = format!(
        "which-model-ai v{} | LPR v{} | {} @ {} ctx{kv_suffix}{slots_suffix} | {}",
        env!("CARGO_PKG_VERSION"),
        LPR_SPEC_VERSION,
        opts.quant,
        opts.context_tokens,
        mode_label,
    );
    let _ = writeln!(out, "{}", st.cyan_bold(&header));
    let _ = writeln!(out, "{}", st.dim(&"-".repeat(header.len().max(72))));

    // 2. Headline LPR rating + plain-English verdict
    let primary = &report.primary_path;
    let headline_p = primary.interactive.max_params_b;
    let rating_tag = format!("Rating: LPR-{headline_p:.1}B");
    let backend_short = short_backend_label(primary.backend);
    let _ = writeln!(
        out,
        "{}  ({} - {})",
        st.bold(&rating_tag),
        primary.device_name,
        backend_short,
    );
    write_verdict_summary(&mut out, report, &prompt_label, opts);
    let _ = writeln!(out);

    // 3. Compact 3-tier capacity table
    let _ = writeln!(
        out,
        "{}",
        st.bold(&format!(
            "CAPACITY TIERS ({} @ {} ctx, {} prompt){kv_suffix}{slots_suffix}",
            opts.quant, opts.context_tokens, prompt_label
        ))
    );
    write_tier_table(&mut out, primary, st);
    if opts.context_tokens >= 16_384 {
        let note = "Note: Headline LPR uses a canonical GQA KV curve (0.32x-3.62x spread across 48 dense GQA models; excludes SWA/MLA). Check exact per-model fit below.";
        let _ = writeln!(out, "  {}", st.dim(note));
    }

    for alt in &report.alternative_paths {
        let _ = writeln!(
            out,
            "  Alt path: {} ({}) -> Realtime {:.1}B | Interactive {:.1}B | Usable {:.1}B",
            alt.device_name,
            short_backend_label(alt.backend),
            alt.realtime.max_params_b,
            alt.interactive.max_params_b,
            alt.usable.max_params_b,
        );
    }
    let _ = writeln!(out);

    // 4. Compact Hardware Measurements
    let _ = writeln!(out, "{}", st.bold("HARDWARE MEASUREMENTS"));
    write_hardware_section(&mut out, opts, snapshot, report, st);
    let _ = writeln!(out);

    // 5. Compatible Open-Weight Models table
    let filters_active = opts.has_model_filters();
    let (visible_models, omitted_too_large): (Vec<&EvaluatedModel>, usize) =
        if opts.explain || filters_active {
            (models.iter().collect(), 0)
        } else {
            select_curated_models_with_omitted(models)
        };
    let _ = writeln!(
        out,
        "{}",
        st.bold(&format!(
            "COMPATIBLE OPEN-WEIGHT MODELS ({} @ {} ctx, {} prompt){kv_suffix}{slots_suffix}",
            opts.quant, opts.context_tokens, prompt_label
        ))
    );
    if visible_models.is_empty() {
        let _ = writeln!(
            out,
            "  No models matched the active filters (--fits / --arch / --family)."
        );
    } else {
        write_models_table(&mut out, &visible_models, &prompt_label, st);
    }

    let has_native_ctx_exceeded = visible_models.iter().any(|m| m.exceeds_native_context);
    if has_native_ctx_exceeded {
        let _ = writeln!(
            out,
            "  * Requested context ({}) exceeds the model's native max context window.",
            opts.context_tokens
        );
    }

    if slots > 1 {
        let _ = writeln!(
            out,
            "  Note: Memory and KV reserve {slots} concurrent slots ({} ctx each); Decode, TPOT, and Prompt stay single-stream (1 active request; multi-user throughput not modeled).",
            opts.context_tokens
        );
    }

    // Explicit VRAM / WDDM spill warning whenever any displayed model uses Hybrid (-ngl K / -ncmoe K)
    if let Some(sample_hybrid) = visible_models.iter().find(|m| {
        m.evaluation.wddm_spill.at_risk
            && matches!(
                m.evaluation.placement,
                ExecutionPlacement::HybridLayerSplit { .. }
                    | ExecutionPlacement::HybridMoeOffload { .. }
            )
    }) {
        let spill = &sample_hybrid.evaluation.wddm_spill;
        let spilled_note = match spill.estimated_spilled_tps {
            Some(tps) if tps > 0.0 => {
                format!(" (e.g., dropping {} to ~{tps:.1} t/s)", sample_hybrid.name)
            }
            _ => String::new(),
        };
        let is_wddm_spill = report.memory_accounting.wddm_shared_spill_pool_bytes > 0
            || spill.silent_wddm_virtualization_likely;
        let warn_line = if is_wddm_spill {
            format!(
                "Warning: Models marked Hybrid (-ngl K / -ncmoe K) exceed local VRAM. Pass -ngl <K> or --n-cpu-moe <K> explicitly in llama.cpp to avoid Windows WDDM Shared GPU Memory spill over PCIe{spilled_note}."
            )
        } else {
            "Warning: Models marked Hybrid (-ngl K / -ncmoe K) exceed local VRAM. Pass -ngl <K> or --n-cpu-moe <K> explicitly in llama.cpp to split across GPU VRAM and host RAM without out-of-memory or host-spill stalls.".to_owned()
        };
        let _ = writeln!(out, "  {}", st.yellow(&warn_line));
    }

    if visible_models.iter().any(|m| {
        matches!(
            m.evaluation.placement,
            ExecutionPlacement::HybridMoeOffload { .. }
        )
    }) {
        let note = "Note: Hybrid (-ncmoe K) estimates are analytical Roofline floors pending paired discrete-GPU llama-bench -ncmoe calibration.";
        let _ = writeln!(out, "  {}", st.dim(note));
    }

    if !opts.explain && !filters_active && visible_models.len() < models.len() {
        let footer = if omitted_too_large > 0 {
            let row_word = if omitted_too_large == 1 {
                "row"
            } else {
                "rows"
            };
            format!(
                "Showing {} of {} verified models ({} larger summary {row_word} omitted). Re-run with --explain to show all {} models and Roofline math.",
                visible_models.len(),
                models.len(),
                omitted_too_large,
                models.len()
            )
        } else {
            format!(
                "Showing {} of {} verified models. Re-run with --explain to show all {} models and Roofline math.",
                visible_models.len(),
                models.len(),
                models.len()
            )
        };
        let _ = writeln!(out, "  {}", st.dim(&footer));
    }

    // 6. --explain mathematical appendix
    if opts.explain {
        let _ = writeln!(out);
        write_explain_appendix(
            &mut out,
            opts,
            snapshot,
            report,
            &visible_models,
            config,
            st,
        );
    }

    out
}

fn write_verdict_summary(
    out: &mut String,
    report: &LprReport,
    prompt_label: &str,
    opts: &CliOptions,
) {
    let primary = &report.primary_path;
    let diag = &primary.interactive.diagnosis;
    let p_int = primary.interactive.max_params_b;
    let p_us = primary.usable.max_params_b;

    if diag.primary == Bottleneck::InsufficientHardware || p_us <= 0.0 {
        let _ = writeln!(
            out,
            "Summary: Insufficient usable memory or measured throughput to run local LLMs at {} @ {} ctx.",
            opts.quant, opts.context_tokens
        );
        return;
    }

    if diag.primary == Bottleneck::PrefillCompute {
        let practical_decode_cap = std::iter::once(primary)
            .chain(report.alternative_paths.iter())
            .map(|path| path.usable.p_bw_b.min(path.usable.p_mem_b))
            .fold(0.0_f64, f64::max);
        if practical_decode_cap >= 1.0 && practical_decode_cap > p_us * 1.25 {
            let range_str = if practical_decode_cap >= 2.0 {
                format!("~1B-{:.0}B", practical_decode_cap.floor())
            } else {
                format!("up to ~{practical_decode_cap:.1}B")
            };
            let _ = writeln!(
                out,
                "Bottleneck: Prompt processing speed ({prompt_label} prefill). Larger {range_str} models still fit in memory and decode at readable speeds (>= 6 t/s), but long prompts take longer to start."
            );
            return;
        }
        let _ = writeln!(
            out,
            "Bottleneck: Prompt processing speed ({prompt_label} prefill) caps smooth interactive models at ~{p_int:.1}B (usable up to ~{p_us:.1}B)."
        );
        return;
    }

    match diag.primary {
        Bottleneck::MemoryCapacity => {
            let mem_kind = match primary.backend {
                BackendKind::DiscreteGpu => "local VRAM",
                BackendKind::UnifiedUmaGpu => "shared UMA memory",
                BackendKind::CpuOnly => "available system RAM",
            };
            let _ = writeln!(
                out,
                "Bottleneck: Memory capacity ({mem_kind}) caps full-offload models at ~{p_int:.1}B for {} @ {} ctx (bandwidth can drive up to {:.1}B at interactive speed).",
                opts.quant, opts.context_tokens, primary.interactive.p_bw_b
            );
        }
        Bottleneck::MemoryBandwidth => {
            let _ = writeln!(
                out,
                "Bottleneck: Memory bandwidth ({:.1} GB/s effective) caps smooth interactive generation (>= 15 t/s) at ~{p_int:.1}B; slower reading-speed models (>= 6 t/s) work up to ~{p_us:.1}B.",
                primary.effective_bandwidth_gb_s
            );
        }
        Bottleneck::PrefillCompute | Bottleneck::InsufficientHardware => {}
    }
}

fn write_tier_table(out: &mut String, path: &PathLprEvaluation, st: Style) {
    let headers = [
        "Tier",
        "Target",
        "Max Params",
        "Memory Cap",
        "Decode Cap",
        "Prefill Cap",
        "Bottleneck",
    ];
    let rows: Vec<[String; 7]> = [
        (&path.realtime, ">= 30 t/s, <= 2s"),
        (&path.interactive, ">= 15 t/s, <= 4s"),
        (&path.usable, ">= 6 t/s, <= 10s"),
    ]
    .into_iter()
    .map(|(r, target)| {
        let tier_label = if r.tier == LprTier::Interactive {
            format!("{} *", r.tier.as_str())
        } else {
            r.tier.as_str().to_owned()
        };
        let prefill_cap = match r.p_comp_b {
            Some(p) => format!("{p:.1}B"),
            None => "N/A".to_owned(),
        };
        let bottleneck = match r.diagnosis.co_bottleneck {
            Some(co) => format!("{} + {}", r.diagnosis.primary, co),
            None => r.diagnosis.primary.to_string(),
        };
        [
            tier_label,
            target.to_owned(),
            format!("{:.1}B", r.max_params_b),
            format!("{:.1}B", r.p_mem_b),
            format!("{:.1}B", r.p_bw_b),
            prefill_cap,
            bottleneck,
        ]
    })
    .collect();

    let mut widths = [0usize; 7];
    for (i, h) in headers.iter().enumerate() {
        widths[i] = h.len();
    }
    for row in &rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.len());
        }
    }

    let _ = writeln!(
        out,
        "  {:<w0$}  {:<w1$}  {:>w2$}  {:>w3$}  {:>w4$}  {:>w5$}  {:<w6$}",
        headers[0],
        headers[1],
        headers[2],
        headers[3],
        headers[4],
        headers[5],
        headers[6],
        w0 = widths[0],
        w1 = widths[1],
        w2 = widths[2],
        w3 = widths[3],
        w4 = widths[4],
        w5 = widths[5],
        w6 = widths[6],
    );
    let sep_len = widths.iter().sum::<usize>() + 12;
    let _ = writeln!(out, "  {}", st.dim(&"-".repeat(sep_len)));

    for row in &rows {
        let _ = writeln!(
            out,
            "  {:<w0$}  {:<w1$}  {:>w2$}  {:>w3$}  {:>w4$}  {:>w5$}  {:<w6$}",
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            row[5],
            row[6],
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2],
            w3 = widths[3],
            w4 = widths[4],
            w5 = widths[5],
            w6 = widths[6],
        );
    }
}

fn write_hardware_section(
    out: &mut String,
    opts: &CliOptions,
    snapshot: &SystemBenchmarkSnapshot,
    report: &LprReport,
    st: Style,
) {
    let cpu = &snapshot.hardware.cpu;
    let mem = &snapshot.hardware.memory;
    let acc = &report.memory_accounting;
    let cb = &snapshot.cpu_bench;

    let simd = format_simd_summary(cpu);
    let cpu_tag = if report.primary_path.backend == BackendKind::CpuOnly {
        "[PRIMARY]"
    } else {
        "[ALT]"
    };
    let _ = writeln!(
        out,
        "  CPU     : {} {} ({}P/{}E, {}T | L3 {:.1} MiB | {})",
        st.bold(cpu_tag),
        cpu.brand,
        cpu.p_cores,
        cpu.e_cores,
        cpu.logical_threads,
        cpu.l3_cache_bytes as f64 / BYTES_PER_MIB,
        simd,
    );

    let read_str = cb
        .ram_read_bandwidth_gb_s
        .map(|r| format!(" (read {r:.2} GB/s)"))
        .unwrap_or_default();
    let int8_str = cb
        .int8_gops
        .map(|v| format!(" | INT8 {v:.1} GOPS"))
        .unwrap_or_default();
    let cpu_tau = cb.thermal_stability_ratio.unwrap_or(1.0);
    let _ = writeln!(
        out,
        "  CPU Perf: STREAM {:.2} GB/s{read_str} | FP32 {:.1}/{:.1} GFLOPS{int8_str} | tau {:.2}",
        cb.ram_bandwidth_gb_s,
        cb.fp32_gflops,
        cb.sustained_fp32_gflops(),
        cpu_tau,
    );
    if cb.bypasses_l3_per_array == Some(false) {
        let warn = "Warning: CPU STREAM array size was capped below 4x L3 cache per array (large-L3 X3D/server CPU or low free RAM); measured DRAM bandwidth may include L3 cache effects.";
        let _ = writeln!(out, "  {}", st.yellow(warn));
    }

    let _ = writeln!(
        out,
        "  Memory  : {:.2} GiB OS RAM ({:.2} GiB free) | Physical pool {:.2} GiB | Combined usable {:.2} GiB",
        mem.total_phys_bytes as f64 / BYTES_PER_GIB,
        mem.avail_phys_bytes as f64 / BYTES_PER_GIB,
        acc.total_physical_pool_bytes as f64 / BYTES_PER_GIB,
        acc.combined_usable_bytes as f64 / BYTES_PER_GIB,
    );

    if snapshot.hardware.gpus.is_empty() {
        let gpu_empty_line = if !cfg!(feature = "gpu") {
            "  GPU     : None (CPU-only build without GPU backend)"
        } else if cfg!(target_os = "windows") {
            "  GPU     : None detected (CPU-only mode; WARP/software adapters excluded)"
        } else {
            "  GPU     : None detected (CPU-only mode; software/headless Vulkan adapters excluded)"
        };
        let _ = writeln!(out, "{gpu_empty_line}");
        return;
    }

    for (idx, gpu) in snapshot.hardware.gpus.iter().enumerate() {
        let arch_label = match gpu.memory_arch {
            GpuMemoryArchitecture::Discrete => "Discrete",
            GpuMemoryArchitecture::UnifiedUma => "Unified UMA",
        };
        let gpu_bench = snapshot.gpu_bench_for(&gpu.id);
        let is_primary_gpu = report.primary_path.backend != BackendKind::CpuOnly
            && gpu_bench.is_some()
            && match report.primary_path.adapter_id.as_deref() {
                Some(primary_id) => primary_id == gpu.id,
                None => report.primary_path.device_name == gpu.name,
            };
        let gpu_tag = if is_primary_gpu {
            "[PRIMARY]"
        } else if gpu_bench.is_some() {
            "[ALT]"
        } else if opts.device == DeviceSelection::CpuOnly {
            "[CPU-ONLY]"
        } else {
            "[UNBENCHED]"
        };
        let gpu_acc = snapshot.hardware.memory_accounting(Some(idx));
        let _ = writeln!(
            out,
            "  GPU [{idx}] : {} {} ({arch_label}, {:?}) | Ded {:.2} GiB | Budget {:.2} GiB (Usable {:.2} GiB)",
            st.bold(gpu_tag),
            gpu.name,
            gpu.compute_class,
            gpu.dedicated_vram_bytes as f64 / BYTES_PER_GIB,
            gpu.local_budget_bytes as f64 / BYTES_PER_GIB,
            gpu_acc.gpu_usable_vram_bytes as f64 / BYTES_PER_GIB,
        );
        if let Some(gb) = gpu_bench {
            let gpu_tau = gb.thermal_stability_ratio.unwrap_or(1.0);
            let pcie = match (gb.pcie_h2d_gb_s, gb.pcie_d2h_gb_s) {
                (Some(h2d), Some(d2h)) => format!("PCIe H2D {h2d:.1} / D2H {d2h:.1} GB/s"),
                _ => "PCIe N/A (UMA)".to_owned(),
            };
            let _ = writeln!(
                out,
                "  GPU Perf: STREAM {:.2} GB/s ({:.0} MiB x3) | FP32 {:.1}/{:.1} GFLOPS | tau {:.2} | {pcie}",
                gb.vram_bandwidth_gb_s,
                gb.buffer_size_bytes as f64 / BYTES_PER_MIB,
                gb.fp32_gflops,
                gb.sustained_fp32_gflops(),
                gpu_tau,
            );
        }
    }
}

fn write_models_table(out: &mut String, models: &[&EvaluatedModel], prompt_label: &str, st: Style) {
    let prompt_col = format!("{prompt_label} Prompt");
    let headers = [
        "Model",
        "Arch",
        "Memory",
        "Decode",
        prompt_col.as_str(),
        "Execution",
        "Status",
    ];

    let rows: Vec<([String; 7], ModelStatus)> = models
        .iter()
        .map(|m| {
            let ev = &m.evaluation;
            let name = if m.exceeds_native_context {
                format!("{} *", m.name)
            } else {
                m.name.clone()
            };
            let arch = match m.architecture {
                ModelArchitecture::Dense => format!("Dense {:.1}B", ev.total_params_b),
                ModelArchitecture::MoE => {
                    format!("MoE {:.1}B/{:.1}B", ev.total_params_b, ev.active_params_b)
                }
            };
            let mem = format!(
                "{:.1} GiB",
                ev.memory_requirement.total_required_bytes as f64 / BYTES_PER_GIB
            );
            let fits = !matches!(ev.placement, ExecutionPlacement::DoesNotFit);
            let decode = if fits && ev.decode_tps > 0.0 {
                format!("{:.1} t/s", ev.decode_tps)
            } else {
                "-".to_owned()
            };
            let ttft = match ev.prefill.ttft_seconds {
                Some(s) if fits => format_duration_short(s),
                _ => "-".to_owned(),
            };
            let exec = format_execution(ev.placement);
            let status = m.status.as_str().to_owned();
            ([name, arch, mem, decode, ttft, exec, status], m.status)
        })
        .collect();

    let mut widths = [0usize; 7];
    for (i, h) in headers.iter().enumerate() {
        widths[i] = h.len();
    }
    for (row, _) in &rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.len());
        }
    }

    let _ = writeln!(
        out,
        "  {:<w0$}  {:<w1$}  {:>w2$}  {:>w3$}  {:>w4$}  {:<w5$}  {:<w6$}",
        headers[0],
        headers[1],
        headers[2],
        headers[3],
        headers[4],
        headers[5],
        headers[6],
        w0 = widths[0],
        w1 = widths[1],
        w2 = widths[2],
        w3 = widths[3],
        w4 = widths[4],
        w5 = widths[5],
        w6 = widths[6],
    );
    let sep_len = widths.iter().sum::<usize>() + 12;
    let _ = writeln!(out, "  {}", st.dim(&"-".repeat(sep_len)));

    for (row, status) in &rows {
        let padded_status = format!("{:<w6$}", row[6], w6 = widths[6]);
        let styled_status = st.status_badge(*status, &padded_status);
        let _ = writeln!(
            out,
            "  {:<w0$}  {:<w1$}  {:>w2$}  {:>w3$}  {:>w4$}  {:<w5$}  {}",
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            row[5],
            styled_status,
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2],
            w3 = widths[3],
            w4 = widths[4],
            w5 = widths[5],
        );
    }
}

fn write_explain_appendix(
    out: &mut String,
    opts: &CliOptions,
    snapshot: &SystemBenchmarkSnapshot,
    report: &LprReport,
    models: &[&EvaluatedModel],
    config: &CalibrationConfig,
    st: Style,
) {
    let _ = writeln!(
        out,
        "{}",
        st.bold("ROOFLINE METHODOLOGY & CALIBRATION (--explain)")
    );
    let _ = writeln!(out, "  Formulas:");
    let _ = writeln!(
        out,
        "    M_req       = M_weights(P_total, bpw_eff) + M_KV(context, arch) + M_overhead(backend, P_total)"
    );
    let _ = writeln!(
        out,
        "    TPS_decode  = min(eta_bw * BW_meas / (M_active_weights + M_KV_read(C/2)), C_eff / FLOPs_tok)"
    );
    let _ = writeln!(
        out,
        "    TTFT        = max(FLOPs_prefill / (tau * C_eff), M_prefill_read / (eta_bw * BW_meas))"
    );
    let _ = writeln!(
        out,
        "    LPR P_max   = min(P_mem, P_bw, P_comp) across Realtime / Interactive / Usable tiers"
    );
    let _ = writeln!(
        out,
        "    LPR KV curve: 40.5 * sqrt(P_B) KiB/tok FP16 (48 dense GQA models: log-log R^2 = 0.54, MAPE = 42.8%, 0.32x-3.62x spread; excludes SWA/MLA). Model table above uses exact config.json KV specs."
    );
    if !snapshot.gpu_benches.is_empty() {
        let is_dx12 = snapshot
            .hardware
            .gpus
            .iter()
            .any(|g| g.id.starts_with("luid:"))
            || (cfg!(target_os = "windows")
                && snapshot
                    .hardware
                    .gpus
                    .iter()
                    .all(|g| !g.id.starts_with("pci:") && !g.id.starts_with("vk:")));
        let prefill_note = if is_dx12 {
            "    GPU prefill : DX12 FXC SM 5.1 measures FP32 FMA (lowered to HLSL mad; not Tensor Cores/WMMA/XMX), scaled by k_comp_vs_fp32; real llama-bench prefill typically varies +/-15-25%."
        } else {
            "    GPU prefill : Vulkan SPIR-V compute measures FP32 FMA (not Tensor Cores/WMMA/XMX), scaled by k_comp_vs_fp32; real llama-bench prefill typically varies +/-15-25%."
        };
        let _ = writeln!(out, "{prefill_note}");
    }

    let _ = writeln!(out, "  Active Coefficients:");
    let tied_surcharge =
        opts.quant.effective_bpw_for_vocab(256_000, true) - opts.quant.effective_bpw();
    let tied_note = if tied_surcharge > 1e-6 {
        format!("; +{tied_surcharge:.2} bpw for >=200k tied vocab")
    } else {
        String::new()
    };
    let _ = writeln!(
        out,
        "    Quantization: {} (effective {:.2} bpw vs {:.4} pure block{tied_note}) | KV: {} ({:.4} B/elem) | n_ubatch = {}",
        opts.quant,
        opts.quant.effective_bpw(),
        opts.quant.pure_block_bpw(),
        report.baseline.kv_dtype.as_str().to_ascii_uppercase(),
        report.baseline.kv_dtype.bytes_per_element(),
        config.prefill_ubatch_tokens,
    );
    if let Some(ref cal_path) = opts.calibration_path {
        let _ = writeln!(
            out,
            "    Calibration : {} (custom overrides loaded; decode_launch_overhead_ms = {:.2} ms)",
            cal_path.display(),
            config.decode_launch_overhead_ms,
        );
    } else if config.decode_launch_overhead_ms > 0.0 {
        let _ = writeln!(
            out,
            "    Launch Floor: decode_launch_overhead_ms = {:.2} ms",
            config.decode_launch_overhead_ms,
        );
    }

    let cpu_tau_eff = resolve_prefill_tau(
        report.baseline.prompt_tokens,
        snapshot.cpu_bench.thermal_stability_ratio,
        config,
    );
    let cpu_prefill_basis = if snapshot.cpu_bench.int8_ops_per_sec().is_some() {
        format!(
            "direct INT8 * eta_comp_cpu_int8 ({:.2})",
            config.eta_comp_for_cpu_int8()
        )
    } else {
        format!(
            "FP32 fallback * k_comp_cpu_vs_fp32 ({:.2})",
            config.k_comp_for_cpu_fp32()
        )
    };
    let _ = writeln!(
        out,
        "    CPU         : eta_bw = {:.2} | prefill = {} | tau_eff = {:.3}",
        config.eta_bw_for_cpu(),
        cpu_prefill_basis,
        cpu_tau_eff,
    );

    for gpu in &snapshot.hardware.gpus {
        if let Some(gb) = snapshot.gpu_bench_for(&gpu.id) {
            let gpu_tau_eff = resolve_prefill_tau(
                report.baseline.prompt_tokens,
                gb.thermal_stability_ratio,
                config,
            );
            let _ = writeln!(
                out,
                "    GPU ({}) : eta_bw = {:.2} | k_comp_vs_fp32 = {:.2} ({:?}) | tau_eff = {:.3}",
                gpu.name,
                config.eta_bw_for_gpu(gpu.memory_arch, gpu.compute_class),
                config.k_comp_for_gpu(gpu.compute_class),
                gpu.compute_class,
                gpu_tau_eff,
            );
        }
    }

    let _ = writeln!(out, "  3-Axis Bottleneck Breakdown (Interactive Tier):");
    for path in std::iter::once(&report.primary_path).chain(report.alternative_paths.iter()) {
        let d = &path.interactive.diagnosis;
        let p_comp_str = d
            .p_comp_b
            .map(|v| format!("{v:.2}B"))
            .unwrap_or_else(|| "N/A".to_owned());
        let headroom = d
            .headroom_ratio
            .map(|h| format!("{h:.2}x"))
            .unwrap_or_else(|| "N/A".to_owned());
        let _ = writeln!(
            out,
            "    {:<12} | P_mem={:.2}B | P_bw={:.2}B | P_comp={} | Primary={} (next ceiling {})",
            short_backend_label(path.backend),
            d.p_mem_b,
            d.p_bw_b,
            p_comp_str,
            d.primary,
            headroom,
        );
    }

    let _ = writeln!(out);
    write_explain_memory_breakdown(
        out,
        models,
        report.baseline.kv_dtype,
        report.baseline.slots,
        st,
    );
}

fn write_explain_memory_breakdown(
    out: &mut String,
    models: &[&EvaluatedModel],
    kv_dtype: KvCacheDtype,
    slots: u32,
    st: Style,
) {
    let slots = slots.max(1);
    let _ = writeln!(
        out,
        "  Memory Breakdown & llama.cpp Inference Flags (llama-cli / llama-server):"
    );
    if models.is_empty() {
        let _ = writeln!(out, "    No models matched the active filters.");
        return;
    }

    let headers = [
        "Model",
        "Weights",
        "KV",
        "Ovhd",
        "Memory",
        "TPOT",
        "llama.cpp Flags",
    ];
    let rows: Vec<[String; 7]> = models
        .iter()
        .map(|m| {
            let ev = &m.evaluation;
            let mem = &ev.memory_requirement;
            let name = if m.exceeds_native_context {
                format!("{} *", m.name)
            } else {
                m.name.clone()
            };
            [
                name,
                format_bytes_compact(mem.weights_bytes),
                format_bytes_compact(mem.kv_cache_bytes),
                format_bytes_compact(mem.runtime_overhead_bytes),
                format_bytes_compact(mem.total_required_bytes),
                format_tpot_ms(ev.tpot_ms),
                format_llama_cpp_flags(ev, slots),
            ]
        })
        .collect();

    let mut widths = [0usize; 7];
    for (i, h) in headers.iter().enumerate() {
        widths[i] = h.len();
    }
    for row in &rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.len());
        }
    }

    let _ = writeln!(
        out,
        "    {:<w0$}  {:>w1$}  {:>w2$}  {:>w3$}  {:>w4$}  {:>w5$}  {}",
        headers[0],
        headers[1],
        headers[2],
        headers[3],
        headers[4],
        headers[5],
        headers[6],
        w0 = widths[0],
        w1 = widths[1],
        w2 = widths[2],
        w3 = widths[3],
        w4 = widths[4],
        w5 = widths[5],
    );
    let sep_len = widths.iter().sum::<usize>() + 12;
    let _ = writeln!(out, "    {}", st.dim(&"-".repeat(sep_len)));

    for row in &rows {
        let _ = writeln!(
            out,
            "    {:<w0$}  {:>w1$}  {:>w2$}  {:>w3$}  {:>w4$}  {:>w5$}  {}",
            row[0],
            row[1],
            row[2],
            row[3],
            row[4],
            row[5],
            row[6],
            w0 = widths[0],
            w1 = widths[1],
            w2 = widths[2],
            w3 = widths[3],
            w4 = widths[4],
            w5 = widths[5],
        );
    }

    let has_hybrid = models.iter().any(|m| {
        matches!(
            m.evaluation.placement,
            ExecutionPlacement::HybridLayerSplit { .. }
                | ExecutionPlacement::HybridMoeOffload { .. }
        )
    });
    let has_does_not_fit = models
        .iter()
        .any(|m| matches!(m.evaluation.placement, ExecutionPlacement::DoesNotFit));

    let _ = writeln!(
        out,
        "    Note: Displayed MiB/GiB values round independently (1 GiB = 1024 MiB); exact byte sums satisfy Weights + KV + Ovhd = Memory (see --json)."
    );
    if has_hybrid {
        let _ = writeln!(
            out,
            "    Note: Hybrid rows sum GPU and CPU runtime reserves in Ovhd and Memory."
        );
    }
    if has_does_not_fit {
        let _ = writeln!(
            out,
            "    Note: DoesNotFit rows show the active device's memory requirement with no runnable flags."
        );
    }
    if kv_dtype != KvCacheDtype::F16 {
        let _ = writeln!(
            out,
            "    Note: Quantized KV cache (-ctk/-ctv) requires Flash Attention in llama.cpp (default -fa auto; fails with -fa off)."
        );
    }
    if slots > 1 {
        let _ = writeln!(
            out,
            "    Note: With explicit -np {slots}, llama-server defaults to static per-slot partitioning (total -c divided by {slots}); passing -kvu/--kv-unified shares -c as one dynamic pool (llama-server only)."
        );
    }
    let _ = writeln!(
        out,
        "    Context Limit: A trailing * on a model name (distinct from \"Interactive *\") marks requested context exceeding config.json max_context (architectural limit, not a RULER-verified effective reasoning context length)."
    );
}

fn format_tpot_ms(tpot_ms: Option<f64>) -> String {
    match tpot_ms {
        Some(ms) if ms.is_finite() && ms > 0.0 => format!("{ms:.1} ms"),
        _ => "-".to_owned(),
    }
}

pub(crate) fn format_bytes_compact(bytes: u64) -> String {
    if bytes == 0 {
        "0.0 MiB".to_owned()
    } else if bytes < BYTES_PER_GIB as u64 {
        let mib = bytes as f64 / BYTES_PER_MIB;
        if mib >= 1023.95 {
            "1.00 GiB".to_owned()
        } else if mib < 0.01 {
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

pub(crate) fn format_llama_cpp_flags(ev: &ModelEvaluation, slots: u32) -> String {
    if matches!(ev.placement, ExecutionPlacement::DoesNotFit) {
        return "-".to_owned();
    }
    let slot_count = slots.max(1);
    let total_ctx = u64::from(ev.context_tokens) * u64::from(slot_count);
    let mut flags = Vec::with_capacity(7);
    if let Some(ngl) = ev.recommended_ngl {
        flags.push(format!("-ngl {ngl}"));
    }
    if let Some(ncmoe) = ev.recommended_ncmoe {
        flags.push(format!("-ncmoe {ncmoe}"));
    }
    flags.push(format!("-c {total_ctx}"));
    if slot_count > 1 {
        flags.push(format!("-np {slot_count}"));
    }
    if ev.kv_dtype != KvCacheDtype::F16 {
        let kv = ev.kv_dtype.as_str();
        flags.push(format!("-ctk {kv} -ctv {kv}"));
    }
    flags.join(" ")
}

fn short_backend_label(backend: BackendKind) -> &'static str {
    match backend {
        BackendKind::DiscreteGpu => "Discrete VRAM",
        BackendKind::UnifiedUmaGpu => "Unified UMA",
        BackendKind::CpuOnly => "CPU RAM",
    }
}

fn format_execution(placement: ExecutionPlacement) -> String {
    match placement {
        ExecutionPlacement::PureVram => "VRAM".to_owned(),
        ExecutionPlacement::UnifiedUmaGpu => "UMA".to_owned(),
        ExecutionPlacement::PureCpuRam => "CPU".to_owned(),
        ExecutionPlacement::HybridLayerSplit { gpu_layers, .. } => {
            format!("Hybrid (-ngl {gpu_layers})")
        }
        ExecutionPlacement::HybridMoeOffload { cpu_moe_layers, .. } => {
            format!("Hybrid (-ncmoe {cpu_moe_layers})")
        }
        ExecutionPlacement::DoesNotFit => "-".to_owned(),
    }
}

fn format_token_count_short(tokens: u32) -> String {
    if tokens >= 1024 && tokens.is_multiple_of(1024) {
        format!("{}K", tokens / 1024)
    } else {
        format!("{tokens}t")
    }
}

fn format_duration_short(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        "-".to_owned()
    } else if seconds < 10.0 {
        format!("{seconds:.1} s")
    } else if seconds < 120.0 {
        format!("{seconds:.0} s")
    } else {
        format!("{:.1} m", seconds / 60.0)
    }
}

fn format_simd_summary(cpu: &crate::platform::CpuInfo) -> String {
    let mut flags = Vec::new();
    if cpu.has_avx512 {
        flags.push("AVX-512");
    } else if cpu.has_avx2 {
        flags.push("AVX2");
    }
    if cpu.has_fma {
        flags.push("FMA");
    }
    if cpu.has_vnni {
        flags.push("VNNI");
    }
    if cpu.has_neon {
        flags.push("NEON");
    }
    if flags.is_empty() {
        "Scalar".to_owned()
    } else {
        flags.join("+")
    }
}
