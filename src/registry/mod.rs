//! Embedded primary-source-verified open-weight LLM registry (`data/models.json`) and
//! batch Roofline evaluation against live hardware benchmark snapshots.
//!
//! All 70 open-weight models (0.14B–671B across 21 families) are verified directly against
//! Hugging Face `config.json` metadata and `safetensors` shard headers, including explicit
//! `head_dim`, Interleaved Sliding-Window Attention (`ISWA`: Gemma 2/3, Olmo 3, EXAONE 4,
//! Trinity-Mini), Multi-head Latent Attention (`MLA`: DeepSeek-V2-Lite, GLM-4.7-Flash,
//! DeepSeek-R1), vision/MTP-stripped text-backbone parameter counts, and sparse MoE active counts.

use crate::engine::lpr::{LprTier, ModelEvaluation, evaluate_model_for_slots};
use crate::engine::quant::{KvCacheDtype, QuantFormat};
use crate::engine::roofline::{
    CalibrationConfig, ExecutionPlacement, KvCacheSpec, ModelSpec, MoeRoutingSpec,
};
use crate::platform::SystemBenchmarkSnapshot;
use serde::{Deserialize, Serialize};

/// Embedded raw JSON payload of `data/models.json` (`< 50 KB`).
pub const EMBEDDED_MODELS_JSON: &str = include_str!("../../data/models.json");

/// Maximum allowed embedded registry file size in bytes (`50 KB`).
pub const MAX_REGISTRY_JSON_BYTES: usize = 50 * 1024;

/// High-level parameter routing architecture of a registered open-weight LLM.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelArchitecture {
    /// Every parameter is active for every token (`active_params_b == total_params_b`).
    Dense,
    /// Sparse Mixture-of-Experts (`active_params_b < total_params_b`).
    MoE,
}

impl ModelArchitecture {
    /// Concise display label (`"Dense"` or `"MoE"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Dense => "Dense",
            Self::MoE => "MoE",
        }
    }
}

/// KV cache attention layout deserialized from `data/models.json`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum KvAttentionConfig {
    /// Standard Dense or MoE GQA / MQA / MHA.
    StandardGqa,
    /// Interleaved Sliding-Window Attention (`llama_kv_cache_iswa`, e.g., Gemma 2/3, Olmo 3,
    /// EXAONE 4, Trinity-Mini).
    InterleavedSwa {
        global_layers: u32,
        local_layers: u32,
        sliding_window: u32,
    },
    /// Multi-head Latent Attention (`DeepSeek-V2-Lite`, GLM-4.7-Flash, DeepSeek-R1, arXiv:2405.04434).
    Mla {
        kv_lora_rank: u32,
        qk_rope_head_dim: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        qk_nope_head_dim: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        v_head_dim: Option<u32>,
    },
}

/// Single primary-source-verified model entry in `data/models.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    /// Concise display name (e.g., `"Llama-3.1-8B-Instruct"`).
    pub name: String,
    /// Canonical Hugging Face repository ID (e.g., `"meta-llama/Llama-3.1-8B-Instruct"`).
    pub repo_id: String,
    /// Optional ungated mirror repo used by `scripts/sync_models.py` for gated HF configs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_mirror: Option<String>,
    /// Model family grouping (`Llama`, `Qwen`, `Gemma`, `Mistral`, `Phi`, `DeepSeek`).
    pub family: String,
    /// Dense vs sparse MoE architecture.
    pub architecture: ModelArchitecture,
    /// Total text-LLM parameters in decimal billions (used for memory allocation).
    pub total_params_b: f64,
    /// Active parameters per token in decimal billions (used for decode & prefill compute).
    pub active_params_b: f64,
    /// Number of transformer layers `L`.
    pub num_layers: u32,
    /// Number of query attention heads `H_q`.
    pub num_attention_heads: u32,
    /// Number of key/value attention heads `H_kv`.
    pub num_kv_heads: u32,
    /// Explicit per-head attention dimension `d_h`.
    pub head_dim: u32,
    /// Native maximum context window from `config.json`.
    pub max_context: u32,
    /// Tokenizer vocabulary size.
    pub vocab_size: u32,
    /// Whether input embedding and LM head weights are tied.
    pub tied_embeddings: bool,
    /// Exact KV cache attention layout (`standard_gqa`, `interleaved_swa`, or `mla`).
    pub kv_attention: KvAttentionConfig,
    /// Optional HF `config.json`-verified routed-expert breakdown for sparse MoE `--n-cpu-moe`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_routing: Option<MoeRoutingSpec>,
}

impl ModelEntry {
    /// Converts this registry entry into an exact [`ModelSpec`] for the Roofline engine.
    #[must_use]
    pub fn to_model_spec(&self) -> ModelSpec {
        let kv_spec = match self.kv_attention {
            KvAttentionConfig::StandardGqa => KvCacheSpec::StandardGqa {
                num_layers: self.num_layers,
                num_kv_heads: self.num_kv_heads,
                head_dim: self.head_dim,
            },
            KvAttentionConfig::InterleavedSwa {
                global_layers,
                local_layers,
                sliding_window,
            } => KvCacheSpec::InterleavedSwa {
                global_layers,
                local_layers,
                num_kv_heads: self.num_kv_heads,
                head_dim: self.head_dim,
                sliding_window,
            },
            KvAttentionConfig::Mla {
                kv_lora_rank,
                qk_rope_head_dim,
                qk_nope_head_dim,
                v_head_dim,
            } => KvCacheSpec::Mla {
                num_layers: self.num_layers,
                kv_lora_rank,
                qk_rope_head_dim,
                qk_nope_head_dim,
                v_head_dim,
            },
        };

        ModelSpec {
            total_params_b: self.total_params_b,
            active_params_b: self.active_params_b,
            num_layers: self.num_layers,
            num_attention_heads: self.num_attention_heads,
            head_dim: self.head_dim,
            kv_spec,
            vocab_size: self.vocab_size,
            tied_embeddings: self.tied_embeddings,
            moe_routing: self.moe_routing,
        }
    }
}

/// Deserialized root container for `data/models.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelRegistry {
    pub schema_version: String,
    pub verified_date: String,
    pub models: Vec<ModelEntry>,
}

/// Plain-English user-facing compatibility status for an evaluated model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelStatus {
    /// Fits memory, `decode >= 30 tok/s`, and `TTFT <= 2.0 s`.
    Realtime,
    /// Fits memory, `decode >= 15 tok/s`, and `TTFT <= 4.0 s`.
    Interactive,
    /// Fits memory, `decode >= 6 tok/s`, and `TTFT <= 10.0 s`.
    Usable,
    /// Fits memory and decodes at readable speed (`>= 6 tok/s`), but prompt TTFT exceeds `10.0 s`.
    SlowPrompt,
    /// Fits memory, but decodes slower than `6 tok/s`.
    Slow,
    /// Exceeds available memory across all viable execution paths.
    TooLarge,
}

impl ModelStatus {
    /// Classifies a concrete [`ModelEvaluation`] into a plain-English [`ModelStatus`].
    #[must_use]
    pub fn from_evaluation(eval: &ModelEvaluation) -> Self {
        if matches!(eval.placement, ExecutionPlacement::DoesNotFit) {
            return Self::TooLarge;
        }
        match eval.achieved_tier {
            Some(LprTier::Realtime) => Self::Realtime,
            Some(LprTier::Interactive) => Self::Interactive,
            Some(LprTier::Usable) => Self::Usable,
            None => {
                if eval.decode_tps >= LprTier::Usable.threshold().min_decode_tps {
                    Self::SlowPrompt
                } else {
                    Self::Slow
                }
            }
        }
    }

    /// Concise plain-English terminal label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Realtime => "Realtime",
            Self::Interactive => "Interactive",
            Self::Usable => "Usable",
            Self::SlowPrompt => "Slow Prompt",
            Self::Slow => "Slow",
            Self::TooLarge => "Too Large",
        }
    }
}

/// Concrete registry model paired with its live hardware [`ModelEvaluation`] and plain-English status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedModel {
    pub name: String,
    pub repo_id: String,
    pub family: String,
    pub architecture: ModelArchitecture,
    pub max_context: u32,
    /// True if the requested `context_tokens` exceeds the model's native `max_context`.
    pub exceeds_native_context: bool,
    pub status: ModelStatus,
    pub evaluation: ModelEvaluation,
}

impl ModelRegistry {
    /// Loads and parses the embedded `data/models.json` registry.
    pub fn load_embedded() -> Result<Self, serde_json::Error> {
        serde_json::from_str(EMBEDDED_MODELS_JSON)
    }

    /// Evaluates every model in the registry against `snapshot` at `(quant, context_tokens)`,
    /// using `prompt_tokens = context_tokens.min(1024)` and FP16 KV cache.
    #[must_use]
    pub fn evaluate_all(
        &self,
        snapshot: &SystemBenchmarkSnapshot,
        gpu_index: Option<usize>,
        quant: QuantFormat,
        context_tokens: u32,
        config: &CalibrationConfig,
    ) -> Vec<EvaluatedModel> {
        let prompt_tokens = context_tokens.min(1024);
        self.evaluate_all_with_options(
            snapshot,
            gpu_index,
            quant,
            context_tokens,
            prompt_tokens,
            KvCacheDtype::F16,
            config,
        )
    }

    /// Evaluates every model in the registry with explicit `prompt_tokens` and `kv_dtype`.
    ///
    /// Uses `kv_eval_tokens = Some(prompt_tokens.max(context_tokens / 2))` so decode evaluation
    /// never inspects a KV fill smaller than the prefilled prompt.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_all_with_options(
        &self,
        snapshot: &SystemBenchmarkSnapshot,
        gpu_index: Option<usize>,
        quant: QuantFormat,
        context_tokens: u32,
        prompt_tokens: u32,
        kv_dtype: KvCacheDtype,
        config: &CalibrationConfig,
    ) -> Vec<EvaluatedModel> {
        self.evaluate_all_with_slots(
            snapshot,
            gpu_index,
            quant,
            context_tokens,
            prompt_tokens,
            kv_dtype,
            1,
            config,
        )
    }

    /// Evaluates every model in the registry reserving `slots` concurrent KV cache windows while
    /// keeping decode throughput, TPOT, prefill TTFT, and `exceeds_native_context` strictly
    /// single-stream (`1` active request).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_all_with_slots(
        &self,
        snapshot: &SystemBenchmarkSnapshot,
        gpu_index: Option<usize>,
        quant: QuantFormat,
        context_tokens: u32,
        prompt_tokens: u32,
        kv_dtype: KvCacheDtype,
        slots: u32,
        config: &CalibrationConfig,
    ) -> Vec<EvaluatedModel> {
        let kv_eval_tokens = Some(prompt_tokens.max(context_tokens / 2));

        self.models
            .iter()
            .map(|entry| {
                let spec = entry.to_model_spec();
                let evaluation = evaluate_model_for_slots(
                    entry.repo_id.clone(),
                    &spec,
                    quant,
                    context_tokens,
                    prompt_tokens,
                    kv_eval_tokens,
                    kv_dtype,
                    slots,
                    snapshot,
                    gpu_index,
                    config,
                );
                let status = ModelStatus::from_evaluation(&evaluation);
                EvaluatedModel {
                    name: entry.name.clone(),
                    repo_id: entry.repo_id.clone(),
                    family: entry.family.clone(),
                    architecture: entry.architecture,
                    max_context: entry.max_context,
                    exceeds_native_context: context_tokens > entry.max_context,
                    status,
                    evaluation,
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::roofline::BYTES_PER_MIB;
    use std::collections::HashSet;

    #[test]
    fn embedded_models_json_is_under_50kb_and_contains_70_valid_models() {
        assert!(
            EMBEDDED_MODELS_JSON.len() < MAX_REGISTRY_JSON_BYTES,
            "data/models.json is {} bytes (>= 50 KB)",
            EMBEDDED_MODELS_JSON.len()
        );

        let registry = ModelRegistry::load_embedded().expect("parse embedded data/models.json");
        assert_eq!(registry.models.len(), 70);

        let mut seen_repos = HashSet::new();
        for m in &registry.models {
            assert!(!m.name.is_empty());
            assert!(
                seen_repos.insert(m.repo_id.as_str()),
                "duplicate {}",
                m.repo_id
            );
            assert!(m.total_params_b > 0.0 && m.total_params_b.is_finite());
            assert!(m.active_params_b > 0.0 && m.active_params_b <= m.total_params_b);
            assert!(m.num_layers > 0);
            assert!(m.num_attention_heads > 0);
            assert!(m.num_kv_heads > 0);
            assert!(m.head_dim > 0);
            assert!(m.max_context >= 4096);
            assert!(m.vocab_size > 0);

            if let KvAttentionConfig::InterleavedSwa {
                global_layers,
                local_layers,
                sliding_window,
            } = m.kv_attention
            {
                assert_eq!(global_layers + local_layers, m.num_layers);
                assert!(sliding_window > 0);
            }
            if m.architecture == ModelArchitecture::MoE {
                assert!(m.active_params_b < m.total_params_b);
            } else {
                assert_eq!(m.active_params_b, m.total_params_b);
            }
        }
    }

    #[test]
    fn registry_fp16_kv_cache_at_4096_matches_primary_source_table() {
        let registry = ModelRegistry::load_embedded().expect("parse embedded data/models.json");
        let expected_mib = [
            ("HuggingFaceTB/SmolLM2-135M-Instruct", 90.0),
            ("google/gemma-3-270m-it", 19.5),
            ("Qwen/Qwen2.5-0.5B-Instruct", 48.0),
            ("Qwen/Qwen3-0.6B", 448.0),
            ("sail/Sailor2-1B-Chat", 96.0),
            ("google/gemma-3-1b-it", 27.0),
            ("meta-llama/Llama-3.2-1B-Instruct", 128.0),
            ("LGAI-EXAONE/EXAONE-4.0-1.2B", 240.0),
            ("allenai/OLMo-2-0425-1B-Instruct", 512.0),
            ("Qwen/Qwen2.5-1.5B-Instruct", 112.0),
            ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 768.0),
            ("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", 112.0),
            ("Qwen/Qwen3-1.7B", 448.0),
            ("google/gemma-2-2b-it", 416.0),
            ("HuggingFaceTB/SmolLM3-3B", 288.0),
            ("Qwen/Qwen2.5-3B-Instruct", 144.0),
            ("meta-llama/Llama-3.2-3B-Instruct", 448.0),
            ("mistralai/Ministral-3-3B-Instruct-2512", 416.0),
            ("ibm-granite/granite-4.2-3b", 320.0),
            ("microsoft/Phi-4-mini-instruct", 512.0),
            ("google/gemma-3-4b-it", 196.0), // 5 global * 4096 + 29 local * 1024 @ 4 KiB/tok
            ("Qwen/Qwen3-4B", 576.0),
            ("arcee-ai/AFM-4.5B", 288.0),
            ("allenai/OLMoE-1B-7B-0125-Instruct", 512.0),
            ("mistralai/Mistral-7B-Instruct-v0.3", 512.0),
            ("allenai/Olmo-3-7B-Think", 2048.0),
            ("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", 224.0),
            ("Qwen/Qwen2.5-7B-Instruct", 224.0),
            ("Qwen/Qwen2.5-Coder-7B-Instruct", 224.0),
            ("XiaomiMiMo/MiMo-7B-RL", 576.0),
            ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", 512.0),
            ("meta-llama/Llama-3.1-8B-Instruct", 512.0),
            ("GoToCompany/llama3-8b-cpt-sahabatai-v1-instruct", 512.0),
            ("swiss-ai/Apertus-8B-Instruct-2509", 512.0),
            ("Qwen/Qwen3-8B", 576.0),
            ("ByteDance-Seed/Seed-Coder-8B-Reasoning", 512.0),
            ("sail/Sailor2-8B-Chat", 256.0),
            ("ibm-granite/granite-4.2-8b", 640.0),
            ("internlm/internlm3-8b-instruct", 192.0),
            ("google/gemma-2-9b-it", 1344.0),
            ("zai-org/GLM-4-9B-0414", 160.0),
            ("google/gemma-3-12b-it", 576.0),
            ("mistralai/Mistral-Nemo-Instruct-2407", 640.0),
            ("mistralai/Ministral-3-14B-Reasoning-2512", 640.0),
            ("ServiceNow-AI/Apriel-1.6-15b-Thinker", 768.0),
            ("microsoft/phi-4", 800.0),
            ("Qwen/Qwen3-14B", 640.0),
            ("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", 768.0),
            ("Qwen/Qwen2.5-14B-Instruct", 768.0),
            ("deepseek-ai/DeepSeek-V2-Lite-Chat", 121.5),
            ("baidu/ERNIE-4.5-21B-A3B-Thinking", 224.0),
            ("mistralai/Devstral-Small-2-24B-Instruct-2512", 640.0),
            ("mistralai/Mistral-Small-24B-Instruct-2501", 640.0),
            ("arcee-ai/Trinity-Mini", 160.0),
            ("google/gemma-3-27b-it", 736.0),
            ("google/gemma-2-27b-it", 1472.0),
            ("zai-org/GLM-4.7-Flash", 211.5),
            ("Qwen/Qwen3-30B-A3B", 384.0),
            ("LGAI-EXAONE/EXAONE-4.0-32B", 1024.0),
            ("allenai/Olmo-3.1-32B-Think", 1024.0),
            ("Qwen/Qwen2.5-32B-Instruct", 1024.0),
            ("Qwen/QwQ-32B", 1024.0),
            ("ByteDance-Seed/Seed-OSS-36B-Instruct", 1024.0),
            ("mistralai/Mixtral-8x7B-Instruct-v0.1", 512.0),
            ("meta-llama/Llama-3.3-70B-Instruct", 1280.0),
            ("Qwen/Qwen2.5-72B-Instruct", 1280.0),
            ("tencent/Hunyuan-A13B-Instruct", 512.0),
            ("zai-org/GLM-4.5-Air", 736.0),
            ("Qwen/Qwen3-235B-A22B-Instruct-2507", 752.0),
            ("deepseek-ai/DeepSeek-R1", 274.5),
        ];

        assert_eq!(expected_mib.len(), registry.models.len());
        for (repo_id, want_mib) in expected_mib {
            let entry = registry
                .models
                .iter()
                .find(|m| m.repo_id == repo_id)
                .unwrap_or_else(|| panic!("missing model {repo_id}"));
            let spec = entry.to_model_spec();
            let got_mib =
                (spec.kv_spec.kv_cache_bytes(4096, KvCacheDtype::F16) as f64) / BYTES_PER_MIB;
            assert!(
                (got_mib - want_mib).abs() < 1e-6,
                "{repo_id}: got {got_mib} MiB, expected {want_mib} MiB"
            );
        }
    }
}
