//! Zero-dependency CLI argument parser built on [`lexopt`].
//!
//! Exit code conventions:
//! - `0`: success, `--help`, or `--version`
//! - `1`: runtime hardware probe / benchmark / serialization error
//! - `2`: invalid flag, missing argument, out-of-range value, or mutually exclusive flags

use crate::engine::quant::{KvCacheDtype, QuantFormat};
use crate::platform::BenchMode;
use crate::registry::{EvaluatedModel, ModelArchitecture, ModelStatus};
use lexopt::prelude::*;
use serde::{Deserialize, Serialize};
use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

/// Minimum supported `--context` length in tokens (`256`).
pub const MIN_CONTEXT_TOKENS: u32 = 256;
/// Maximum supported `--context` length in tokens (`1,048,576`).
pub const MAX_CONTEXT_TOKENS: u32 = 1_048_576;
/// Default target context window (`4096` tokens, matching LPR v1.0 baseline).
pub const DEFAULT_CONTEXT_TOKENS: u32 = 4_096;
/// Default prompt prefill length (`1024` tokens, capped at `context_tokens`).
pub const DEFAULT_PROMPT_TOKENS: u32 = 1_024;
/// Minimum concurrent KV cache slot count (`1`).
pub const MIN_SLOTS: u32 = 1;
/// Default concurrent KV cache slot count (`1`).
pub const DEFAULT_SLOTS: u32 = 1;
/// Maximum concurrent KV cache slot count (`128`).
pub const MAX_SLOTS: u32 = 128;

/// Target execution device selection parsed from `--device`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceSelection {
    /// Automatically benchmark the preferred hardware GPU (if any) alongside CPU.
    #[default]
    Auto,
    /// Skip GPU benchmarking and evaluate CPU-only execution.
    CpuOnly,
    /// Benchmark a specific detected hardware GPU by 0-based index.
    GpuIndex(usize),
}

impl DeviceSelection {
    /// Concise string representation for JSON options and diagnostics.
    #[must_use]
    pub fn display_label(self) -> String {
        match self {
            Self::Auto => "auto".to_owned(),
            Self::CpuOnly => "cpu".to_owned(),
            Self::GpuIndex(idx) => idx.to_string(),
        }
    }
}

/// Validated runtime options parsed from CLI arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliOptions {
    pub json: bool,
    pub context_tokens: u32,
    pub prompt_tokens: Option<u32>,
    pub quant: QuantFormat,
    pub kv_quant: KvCacheDtype,
    pub slots: u32,
    pub mode: BenchMode,
    pub explain: bool,
    pub device: DeviceSelection,
    pub all_gpus: bool,
    pub calibration_path: Option<PathBuf>,
    pub fits_only: bool,
    pub arch_filter: Option<ModelArchitecture>,
    pub family_filter: Option<String>,
    pub no_color: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            json: false,
            context_tokens: DEFAULT_CONTEXT_TOKENS,
            prompt_tokens: None,
            quant: QuantFormat::Q4_K_M,
            kv_quant: KvCacheDtype::F16,
            slots: DEFAULT_SLOTS,
            mode: BenchMode::Standard,
            explain: false,
            device: DeviceSelection::Auto,
            all_gpus: false,
            calibration_path: None,
            fits_only: false,
            arch_filter: None,
            family_filter: None,
            no_color: false,
        }
    }
}

impl CliOptions {
    /// Resolves the effective prompt length (`--prompt` if set, otherwise `min(context_tokens, 1024)`).
    #[must_use]
    pub const fn effective_prompt_tokens(&self) -> u32 {
        match self.prompt_tokens {
            Some(p) => p,
            None => {
                if self.context_tokens < DEFAULT_PROMPT_TOKENS {
                    self.context_tokens
                } else {
                    DEFAULT_PROMPT_TOKENS
                }
            }
        }
    }

    /// True if any display/output filter (`--fits`, `--arch`, or `--family`) is active.
    #[must_use]
    pub const fn has_model_filters(&self) -> bool {
        self.fits_only || self.arch_filter.is_some() || self.family_filter.is_some()
    }

    /// Returns true if `model` matches all active `--fits`, `--arch`, and `--family` filters.
    #[must_use]
    pub fn matches_model(&self, model: &EvaluatedModel) -> bool {
        if self.fits_only && model.status == ModelStatus::TooLarge {
            return false;
        }
        if let Some(arch) = self.arch_filter
            && model.architecture != arch
        {
            return false;
        }
        if let Some(ref fam) = self.family_filter {
            let needle = fam.to_ascii_lowercase();
            if !model.family.to_ascii_lowercase().contains(&needle) {
                return false;
            }
        }
        true
    }
}

/// Top-level CLI action returned by [`parse_args`] and [`parse_args_from`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliAction {
    Run(CliOptions),
    Help,
    Version,
}

/// Usage / argument validation error mapped to exit code `2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliError {
    pub message: String,
}

impl CliError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for CliError {}

/// Parses CLI arguments from the current process environment (`std::env::args_os()`).
pub fn parse_args() -> Result<CliAction, CliError> {
    parse_with_parser(lexopt::Parser::from_env())
}

/// Parses CLI arguments from an explicit iterator (excluding program name `argv[0]`).
pub fn parse_args_from<I, S>(args: I) -> Result<CliAction, CliError>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    let iter = std::iter::once(OsString::from("which-model-ai"))
        .chain(args.into_iter().map(Into::into));
    parse_with_parser(lexopt::Parser::from_iter(iter))
}

fn parse_with_parser(mut parser: lexopt::Parser) -> Result<CliAction, CliError> {
    let mut opts = CliOptions::default();
    let mut selected_mode: Option<BenchMode> = None;

    while let Some(arg) = parser.next().map_err(|e| CliError::new(e.to_string()))? {
        match arg {
            Short('h') | Long("help") => return Ok(CliAction::Help),
            Short('V') | Long("version") => return Ok(CliAction::Version),
            Long("json") => opts.json = true,
            Long("explain") => opts.explain = true,
            Long("no-color") => opts.no_color = true,
            Long("quick") => {
                set_exclusive_mode(&mut selected_mode, BenchMode::Quick)?;
                opts.mode = BenchMode::Quick;
            }
            Long("standard") => {
                set_exclusive_mode(&mut selected_mode, BenchMode::Standard)?;
                opts.mode = BenchMode::Standard;
            }
            Long("soak") => {
                set_exclusive_mode(&mut selected_mode, BenchMode::Soak)?;
                opts.mode = BenchMode::Soak;
            }
            Long("context") => {
                let raw: String = parser
                    .value()
                    .map_err(|e| CliError::new(e.to_string()))?
                    .string()
                    .map_err(|e| CliError::new(e.to_string()))?;
                let tokens = raw.parse::<u32>().map_err(|_| {
                    CliError::new(format!(
                        "invalid --context value `{raw}`: expected an integer between {MIN_CONTEXT_TOKENS} and {MAX_CONTEXT_TOKENS}"
                    ))
                })?;
                if !(MIN_CONTEXT_TOKENS..=MAX_CONTEXT_TOKENS).contains(&tokens) {
                    return Err(CliError::new(format!(
                        "--context value {tokens} out of range (expected {MIN_CONTEXT_TOKENS}..={MAX_CONTEXT_TOKENS})"
                    )));
                }
                opts.context_tokens = tokens;
            }
            Long("quant") => {
                let raw: String = parser
                    .value()
                    .map_err(|e| CliError::new(e.to_string()))?
                    .string()
                    .map_err(|e| CliError::new(e.to_string()))?;
                opts.quant = QuantFormat::from_str(&raw).map_err(|_| {
                    CliError::new(format!(
                        "invalid --quant value `{raw}`: expected one of F16, Q8_0, Q6_K, Q4_K_M, Q3_K_M"
                    ))
                })?;
            }
            Long("kv-quant") => {
                let raw: String = parser
                    .value()
                    .map_err(|e| CliError::new(e.to_string()))?
                    .string()
                    .map_err(|e| CliError::new(e.to_string()))?;
                opts.kv_quant = KvCacheDtype::from_str(&raw).map_err(|_| {
                    CliError::new(format!(
                        "invalid --kv-quant value `{raw}`: expected one of F16, Q8_0, Q4_0"
                    ))
                })?;
            }
            Long("slots") => {
                let raw: String = parser
                    .value()
                    .map_err(|e| CliError::new(e.to_string()))?
                    .string()
                    .map_err(|e| CliError::new(e.to_string()))?;
                let slots = raw.parse::<u32>().map_err(|_| {
                    CliError::new(format!(
                        "invalid --slots value `{raw}`: expected an integer between {MIN_SLOTS} and {MAX_SLOTS}"
                    ))
                })?;
                if !(MIN_SLOTS..=MAX_SLOTS).contains(&slots) {
                    return Err(CliError::new(format!(
                        "--slots value {slots} out of range (expected {MIN_SLOTS}..={MAX_SLOTS})"
                    )));
                }
                opts.slots = slots;
            }
            Long("prompt") => {
                let raw: String = parser
                    .value()
                    .map_err(|e| CliError::new(e.to_string()))?
                    .string()
                    .map_err(|e| CliError::new(e.to_string()))?;
                let tokens = raw.parse::<u32>().map_err(|_| {
                    CliError::new(format!(
                        "invalid --prompt value `{raw}`: expected an integer between 1 and {MAX_CONTEXT_TOKENS}"
                    ))
                })?;
                if tokens == 0 || tokens > MAX_CONTEXT_TOKENS {
                    return Err(CliError::new(format!(
                        "--prompt value {tokens} out of range (expected 1..={MAX_CONTEXT_TOKENS})"
                    )));
                }
                opts.prompt_tokens = Some(tokens);
            }
            Long("device") => {
                let raw: String = parser
                    .value()
                    .map_err(|e| CliError::new(e.to_string()))?
                    .string()
                    .map_err(|e| CliError::new(e.to_string()))?;
                opts.device = parse_device_value(&raw)?;
            }
            Long("all-gpus") => opts.all_gpus = true,
            Long("calibration") => {
                let raw = parser.value().map_err(|e| CliError::new(e.to_string()))?;
                if raw.is_empty() {
                    return Err(CliError::new("--calibration path cannot be empty"));
                }
                opts.calibration_path = Some(PathBuf::from(raw));
            }
            Long("fits") => opts.fits_only = true,
            Long("arch") => {
                let raw: String = parser
                    .value()
                    .map_err(|e| CliError::new(e.to_string()))?
                    .string()
                    .map_err(|e| CliError::new(e.to_string()))?;
                opts.arch_filter = Some(parse_arch_value(&raw)?);
            }
            Long("family") => {
                let raw: String = parser
                    .value()
                    .map_err(|e| CliError::new(e.to_string()))?
                    .string()
                    .map_err(|e| CliError::new(e.to_string()))?;
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(CliError::new("--family value cannot be empty"));
                }
                opts.family_filter = Some(trimmed.to_owned());
            }
            other => {
                return Err(CliError::new(other.unexpected().to_string()));
            }
        }
    }

    // Cross-validate after loop so flag ordering never breaks.
    if let Some(prompt) = opts.prompt_tokens
        && prompt > opts.context_tokens
    {
        return Err(CliError::new(format!(
            "--prompt value {prompt} exceeds --context value {} (prompt must fit within context window)",
            opts.context_tokens
        )));
    }
    if opts.all_gpus && opts.device != DeviceSelection::Auto {
        return Err(CliError::new(
            "cannot combine --all-gpus with an explicit --device target",
        ));
    }

    Ok(CliAction::Run(opts))
}

fn set_exclusive_mode(slot: &mut Option<BenchMode>, next: BenchMode) -> Result<(), CliError> {
    if let Some(prev) = *slot
        && prev != next
    {
        return Err(CliError::new(format!(
            "conflicting benchmark modes: cannot combine --{} and --{}",
            mode_flag_name(prev),
            mode_flag_name(next),
        )));
    }
    *slot = Some(next);
    Ok(())
}

const fn mode_flag_name(mode: BenchMode) -> &'static str {
    match mode {
        BenchMode::Quick => "quick",
        BenchMode::Standard => "standard",
        BenchMode::Soak => "soak",
    }
}

fn parse_device_value(val: &str) -> Result<DeviceSelection, CliError> {
    if val.eq_ignore_ascii_case("auto") {
        Ok(DeviceSelection::Auto)
    } else if val.eq_ignore_ascii_case("cpu") {
        Ok(DeviceSelection::CpuOnly)
    } else {
        val.parse::<usize>()
            .map(DeviceSelection::GpuIndex)
            .map_err(|_| {
                CliError::new(format!(
                    "invalid --device value `{val}`: expected `auto`, `cpu`, or a 0-based GPU index"
                ))
            })
    }
}

fn parse_arch_value(val: &str) -> Result<ModelArchitecture, CliError> {
    if val.eq_ignore_ascii_case("dense") {
        Ok(ModelArchitecture::Dense)
    } else if val.eq_ignore_ascii_case("moe") {
        Ok(ModelArchitecture::MoE)
    } else {
        Err(CliError::new(format!(
            "invalid --arch value `{val}`: expected `dense` or `moe`"
        )))
    }
}

/// Concise plain-English `--help` text (zero emojis, zero fluff).
#[must_use]
pub fn help_text() -> String {
    format!(
        "\
which-model-ai v{} - Hardware-grounded local LLM estimator and LPR v1.0 benchmark

USAGE:
    which-model-ai [OPTIONS]

OPTIONS:
    --context <TOKENS>   Target context window in tokens (default: 4096, range: 256..=1048576)
    --prompt <TOKENS>    Prompt prefill length for TTFT (default: min(context, 1024), range: 1..=context)
    --quant <FORMAT>     Weight quantization: F16, Q8_0, Q6_K, Q4_K_M, Q3_K_M (default: Q4_K_M)
    --kv-quant <FORMAT>  KV cache precision: F16, Q8_0, Q4_0 (default: F16; matches llama.cpp -ctk/-ctv)
    --slots <N>          Concurrent KV cache slots (default: 1, range: 1..=128; scales KV memory only)
    --quick              Fast screening benchmark (~2 s sustained CPU, ~0.8 s GPU)
    --standard           Standard sustained benchmark (~6 s CPU, ~2.5 s GPU; default)
    --soak               Extended thermal soak benchmark (~45 s CPU, ~15 s GPU)
    --device <TARGET>    Target device: auto, cpu, or 0-based GPU index (default: auto)
    --all-gpus           Benchmark every detected hardware GPU and compare them together
    --calibration <PATH> Load partial or full JSON CalibrationConfig overrides (BOM-safe)
    --fits               Show only models that fit in memory (hides Too Large rows)
    --arch <TYPE>        Filter models by architecture: dense or moe
    --family <NAME>      Filter models by family name substring (case-insensitive, e.g. Qwen)
    --explain            Show all 70 verified models, Roofline formulas, and calibration math
    --json               Emit machine-readable v1.0 JSON report to stdout
    --no-color           Disable ANSI terminal colors (also honors NO_COLOR env var)
    -h, --help           Print help and exit
    -V, --version        Print version and exit
",
        env!("CARGO_PKG_VERSION")
    )
}

/// Concise `--version` text.
#[must_use]
pub fn version_text() -> String {
    format!("which-model-ai {}", env!("CARGO_PKG_VERSION"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_defaults_and_valid_flags_parse_cleanly() {
        assert_eq!(
            parse_args_from::<[&str; 0], &str>([]).unwrap(),
            CliAction::Run(CliOptions::default())
        );

        let parsed = parse_args_from([
            "--quick",
            "--quant",
            "q8_0",
            "--kv-quant",
            "q4_0",
            "--slots",
            "4",
            "--prompt",
            "2048",
            "--context",
            "8192",
            "--device",
            "cpu",
            "--explain",
            "--no-color",
            "--json",
        ])
        .unwrap();

        assert_eq!(
            parsed,
            CliAction::Run(CliOptions {
                json: true,
                context_tokens: 8192,
                prompt_tokens: Some(2048),
                quant: QuantFormat::Q8_0,
                kv_quant: KvCacheDtype::Q4_0,
                slots: 4,
                mode: BenchMode::Quick,
                explain: true,
                device: DeviceSelection::CpuOnly,
                all_gpus: false,
                calibration_path: None,
                fits_only: false,
                arch_filter: None,
                family_filter: None,
                no_color: true,
            })
        );

        let extra = parse_args_from([
            "--all-gpus",
            "--calibration",
            "my cal.json",
            "--fits",
            "--arch",
            "moe",
            "--family",
            "Qwen",
        ])
        .unwrap();
        assert_eq!(
            extra,
            CliAction::Run(CliOptions {
                all_gpus: true,
                calibration_path: Some(PathBuf::from("my cal.json")),
                fits_only: true,
                arch_filter: Some(ModelArchitecture::MoE),
                family_filter: Some("Qwen".to_owned()),
                ..CliOptions::default()
            })
        );

        // Reverse order (--prompt before --context) and default prompt capping at min(ctx, 1024)
        let small_ctx = parse_args_from(["--context", "512"]).unwrap();
        let CliAction::Run(small_opts) = small_ctx else {
            panic!("expected Run");
        };
        assert_eq!(small_opts.effective_prompt_tokens(), 512);

        assert_eq!(
            parse_args_from(["--device=0", "--soak"]).unwrap(),
            CliAction::Run(CliOptions {
                mode: BenchMode::Soak,
                device: DeviceSelection::GpuIndex(0),
                ..CliOptions::default()
            })
        );

        assert_eq!(parse_args_from(["-h"]).unwrap(), CliAction::Help);
        assert_eq!(parse_args_from(["--help"]).unwrap(), CliAction::Help);
        assert_eq!(parse_args_from(["-V"]).unwrap(), CliAction::Version);
        assert_eq!(parse_args_from(["--version"]).unwrap(), CliAction::Version);
    }

    #[test]
    fn cli_rejects_conflicts_out_of_range_and_unknown_flags_without_panic() {
        // Mutually exclusive benchmark modes
        assert!(parse_args_from(["--quick", "--soak"]).is_err());
        assert!(parse_args_from(["--soak", "--quick"]).is_err());

        // Context bounds (256..=1_048_576)
        assert!(parse_args_from(["--context", "128"]).is_err());
        assert!(parse_args_from(["--context", "2097152"]).is_err());
        assert!(parse_args_from(["--context", "notanumber"]).is_err());
        assert!(parse_args_from(["--context"]).is_err());
        assert!(parse_args_from(["--context", "256"]).is_ok());
        assert!(parse_args_from(["--context", "1048576"]).is_ok());

        // Prompt bounds (1..=context_tokens)
        assert!(parse_args_from(["--prompt", "0"]).is_err());
        assert!(parse_args_from(["--prompt", "8192"]).is_err()); // exceeds default 4096 ctx
        assert!(parse_args_from(["--context", "512", "--prompt", "1024"]).is_err());
        assert!(parse_args_from(["--prompt", "abc"]).is_err());
        assert!(parse_args_from(["--prompt", "1", "--context", "256"]).is_ok());

        // Quantization validation (case-insensitive valid, invalid rejected)
        for q in ["f16", "Q8_0", "q6_k", "q4_k_m", "Q3_K_M"] {
            assert!(parse_args_from(["--quant", q]).is_ok(), "quant {q}");
        }
        assert!(parse_args_from(["--quant", "Q2_K_BOGUS"]).is_err());

        // KV cache quantization validation
        for kv in ["f16", "FP16", "q8_0", "Q8", "q4_0", "Q4"] {
            assert!(parse_args_from(["--kv-quant", kv]).is_ok(), "kv {kv}");
        }
        assert!(parse_args_from(["--kv-quant", "Q2_K"]).is_err());

        // Device validation
        assert!(parse_args_from(["--device", "gpu0"]).is_err());
        assert!(parse_args_from(["--device", "-1"]).is_err());

        // Unknown flags / stray positional args
        assert!(parse_args_from(["--unknown-flag"]).is_err());
        assert!(parse_args_from(["stray-arg"]).is_err());

        // --all-gpus conflicts with explicit --device
        assert!(parse_args_from(["--all-gpus", "--device", "0"]).is_err());
        assert!(parse_args_from(["--device", "cpu", "--all-gpus"]).is_err());
        assert!(parse_args_from(["--all-gpus", "--device", "auto"]).is_ok());

        // --arch / --family / --calibration validation
        assert!(parse_args_from(["--arch", "transformer"]).is_err());
        assert!(parse_args_from(["--family", "   "]).is_err());
        assert!(parse_args_from(["--calibration", ""]).is_err());

        // --slots validation (1..=128)
        assert_eq!(CliOptions::default().slots, 1);
        assert_eq!(
            parse_args_from(["--slots", "128"]).unwrap(),
            CliAction::Run(CliOptions {
                slots: 128,
                ..CliOptions::default()
            })
        );
        assert!(parse_args_from(["--slots", "0"]).is_err());
        assert!(parse_args_from(["--slots", "129"]).is_err());
        assert!(parse_args_from(["--slots", "abc"]).is_err());
        assert!(parse_args_from(["--slots"]).is_err());
    }
}
