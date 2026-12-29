//! Stable versioned (`schema_version = "1.0"`) machine-readable JSON output for `--json`.

use crate::cli::CliOptions;
use crate::engine::lpr::{LprReport, ModelEvaluation};
use crate::platform::{
    BenchMode, CpuBenchmarkResult, GpuBenchmarkResult, SystemBenchmarkSnapshot, SystemHardwareInfo,
};
use crate::registry::{EvaluatedModel, ModelArchitecture, ModelStatus};
use serde::{Deserialize, Serialize};

/// Stable CLI JSON output schema version.
pub const JSON_SCHEMA_VERSION: &str = "1.0";

/// Effective runtime CLI options serialized into the JSON report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JsonOptions {
    pub quant: String,
    #[serde(default = "default_kv_quant")]
    pub kv_quant: String,
    #[serde(default = "default_slots", skip_serializing_if = "is_default_slots")]
    pub slots: u32,
    pub context_tokens: u32,
    pub prompt_tokens: u32,
    pub mode: BenchMode,
    pub device: String,
    pub explain: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub all_gpus: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fits_only: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arch_filter: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family_filter: Option<String>,
}

fn default_kv_quant() -> String {
    "f16".to_owned()
}

fn default_slots() -> u32 {
    1
}

fn is_default_slots(slots: &u32) -> bool {
    *slots == 1
}

/// Measured CPU and GPU benchmark payload serialized into the JSON report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonBenchmarks {
    pub cpu: CpuBenchmarkResult,
    pub gpus: Vec<GpuBenchmarkResult>,
}

/// Single evaluated open-weight model entry inside [`CliJsonReport::models`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonModelEvaluation {
    pub name: String,
    pub repo_id: String,
    pub family: String,
    pub architecture: ModelArchitecture,
    pub max_context: u32,
    pub exceeds_native_context: bool,
    pub status: ModelStatus,
    pub evaluation: ModelEvaluation,
}

impl From<&EvaluatedModel> for JsonModelEvaluation {
    fn from(m: &EvaluatedModel) -> Self {
        Self {
            name: m.name.clone(),
            repo_id: m.repo_id.clone(),
            family: m.family.clone(),
            architecture: m.architecture,
            max_context: m.max_context,
            exceeds_native_context: m.exceeds_native_context,
            status: m.status,
            evaluation: m.evaluation.clone(),
        }
    }
}

/// Complete top-level `--json` report (`schema_version = "1.0"`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CliJsonReport {
    pub schema_version: String,
    pub tool_version: String,
    pub options: JsonOptions,
    pub hardware: SystemHardwareInfo,
    pub benchmarks: JsonBenchmarks,
    pub lpr: LprReport,
    pub models: Vec<JsonModelEvaluation>,
}

impl CliJsonReport {
    /// Builds a complete [`CliJsonReport`] from live telemetry, LPR report, and evaluated models.
    #[must_use]
    pub fn build(
        opts: &CliOptions,
        snapshot: &SystemBenchmarkSnapshot,
        lpr: &LprReport,
        models: &[EvaluatedModel],
    ) -> Self {
        Self {
            schema_version: JSON_SCHEMA_VERSION.to_owned(),
            tool_version: env!("CARGO_PKG_VERSION").to_owned(),
            options: JsonOptions {
                quant: opts.quant.as_str().to_owned(),
                kv_quant: opts.kv_quant.as_str().to_owned(),
                slots: opts.slots,
                context_tokens: opts.context_tokens,
                prompt_tokens: opts.effective_prompt_tokens(),
                mode: opts.mode,
                device: opts.device.display_label(),
                explain: opts.explain,
                all_gpus: opts.all_gpus.then_some(true),
                calibration_file: opts
                    .calibration_path
                    .as_ref()
                    .map(|p| p.display().to_string()),
                fits_only: opts.fits_only.then_some(true),
                arch_filter: opts.arch_filter.map(|a| a.as_str().to_ascii_lowercase()),
                family_filter: opts.family_filter.clone(),
            },
            hardware: snapshot.hardware.clone(),
            benchmarks: JsonBenchmarks {
                cpu: snapshot.cpu_bench,
                gpus: snapshot.gpu_benches.clone(),
            },
            lpr: lpr.clone(),
            models: models.iter().map(JsonModelEvaluation::from).collect(),
        }
    }

    /// Serializes this report to human-readable pretty JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Serializes this report to compact single-line JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }
}
