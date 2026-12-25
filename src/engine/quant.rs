//! Verified file-level GGUF quantization bitrates and KV cache precision types.
//!
//! # Primary Source Basis (`docs/research_models_and_math.md` §2.1–§2.2)
//! Pure GGML block layouts (`ggml/src/ggml-common.h`) define `block_q4_K = 4.50 bpw` and
//! `block_q3_K = 3.4375 bpw`. However, `llama-quantize` (`src/llama-quant.cpp`,
//! `llama_tensor_get_type_impl`) promotes `output.weight`, tied `token_embd.weight`, and ~50% of
//! `attn_v`/`ffn_down` layers to `Q6_K`/`Q5_K`/`Q4_K` while keeping 1D norm tensors in `F32`.
//! Empirical file-size verification across 7 Hugging Face GGUF repositories (8B–70B) proves the
//! real file-level effective bitrates used below (`+8.2%` on `Q4_K_M`, `+15.2%` on `Q3_K_M`).

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Decimal billion parameters (`10^9`, matching Hugging Face `safetensors.total`).
pub const PARAMS_PER_BILLION: f64 = 1_000_000_000.0;

/// Supported GGUF weight quantization presets ordered from highest to lowest precision.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QuantFormat {
    /// 16-bit half-precision weights (`16.01` effective file-level bpw).
    F16,
    /// 8-bit uniform block quantization (`8.51` effective file-level bpw).
    Q8_0,
    /// 6-bit K-quant (`6.57` effective file-level bpw).
    Q6_K,
    /// 4-bit medium K-quant mixed preset (`4.87` effective file-level bpw; LPR v1.0 standard).
    Q4_K_M,
    /// 3-bit medium K-quant mixed preset (`3.96` effective file-level bpw).
    Q3_K_M,
}

impl QuantFormat {
    /// All supported GGUF quantization formats ordered from highest to lowest quality.
    pub const ALL: [Self; 5] = [
        Self::F16,
        Self::Q8_0,
        Self::Q6_K,
        Self::Q4_K_M,
        Self::Q3_K_M,
    ];

    /// Verified effective file-level GGUF bits per weight (`bpw`) including `llama-quant.cpp`
    /// mixed-precision tensor promotions and 1D `F32` norms (`docs/research_models_and_math.md` §2.2).
    #[must_use]
    pub const fn effective_bpw(self) -> f64 {
        match self {
            Self::F16 => 16.01,
            Self::Q8_0 => 8.51,
            Self::Q6_K => 6.57,
            Self::Q4_K_M => 4.87,
            Self::Q3_K_M => 3.96,
        }
    }

    /// Pure block-struct bits per weight directly from `ggml/src/ggml-common.h` (without
    /// mixed-preset promotions; provided for transparency and diagnostic comparison).
    #[must_use]
    pub const fn pure_block_bpw(self) -> f64 {
        match self {
            Self::F16 => 16.0,
            Self::Q8_0 => 8.5,
            Self::Q6_K => 6.5625,
            Self::Q4_K_M => 4.5,
            Self::Q3_K_M => 3.4375,
        }
    }

    /// Effective file-level bytes per parameter (`effective_bpw / 8.0`).
    #[must_use]
    pub const fn effective_bytes_per_param(self) -> f64 {
        self.effective_bpw() / 8.0
    }

    /// Optional model-specific effective `bpw` refinement accounting for large tied vocabularies
    /// (`>= 200k` tokens, e.g., Gemma 2/3 256k–262k vocab promoted to `Q6_K` adds `+0.08 bpw` on
    /// `Q4_K_M` / `Q3_K_M` per `docs/research_models_and_math.md` §2.2).
    #[must_use]
    pub const fn effective_bpw_for_vocab(self, vocab_size: u32, tied_embeddings: bool) -> f64 {
        let base = self.effective_bpw();
        if tied_embeddings && vocab_size >= 200_000 {
            match self {
                Self::Q4_K_M | Self::Q3_K_M => base + 0.08,
                Self::F16 | Self::Q8_0 | Self::Q6_K => base,
            }
        } else {
            base
        }
    }

    /// Exact estimated GGUF weight payload in floating-point **bytes** for `params_billions`
    /// decimal-billion parameters (`0.0` if non-finite or `<= 0.0`).
    #[must_use]
    pub fn weights_bytes_f64(self, params_billions: f64) -> f64 {
        if !params_billions.is_finite() || params_billions <= 0.0 {
            return 0.0;
        }
        params_billions * PARAMS_PER_BILLION * self.effective_bytes_per_param()
    }

    /// Exact estimated GGUF weight payload in `u64` **bytes** (safely clamped on overflow).
    #[must_use]
    pub fn weights_bytes(self, params_billions: f64) -> u64 {
        f64_to_u64_bytes(self.weights_bytes_f64(params_billions))
    }

    /// Model-aware GGUF weight payload in floating-point **bytes** using [`Self::effective_bpw_for_vocab`].
    #[must_use]
    pub fn weights_bytes_for_vocab_f64(
        self,
        params_billions: f64,
        vocab_size: u32,
        tied_embeddings: bool,
    ) -> f64 {
        if !params_billions.is_finite() || params_billions <= 0.0 {
            return 0.0;
        }
        let bpw = self.effective_bpw_for_vocab(vocab_size, tied_embeddings);
        params_billions * PARAMS_PER_BILLION * (bpw / 8.0)
    }

    /// Model-aware GGUF weight payload in `u64` **bytes** using [`Self::effective_bpw_for_vocab`].
    #[must_use]
    pub fn weights_bytes_for_vocab(
        self,
        params_billions: f64,
        vocab_size: u32,
        tied_embeddings: bool,
    ) -> u64 {
        f64_to_u64_bytes(self.weights_bytes_for_vocab_f64(
            params_billions,
            vocab_size,
            tied_embeddings,
        ))
    }

    /// Canonical CLI / display name matching GGUF naming conventions.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "F16",
            Self::Q8_0 => "Q8_0",
            Self::Q6_K => "Q6_K",
            Self::Q4_K_M => "Q4_K_M",
            Self::Q3_K_M => "Q3_K_M",
        }
    }
}

impl fmt::Display for QuantFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for QuantFormat {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "F16" | "FP16" | "BF16" => Ok(Self::F16),
            "Q8_0" | "Q8" => Ok(Self::Q8_0),
            "Q6_K" | "Q6" => Ok(Self::Q6_K),
            "Q4_K_M" | "Q4" => Ok(Self::Q4_K_M),
            "Q3_K_M" | "Q3" => Ok(Self::Q3_K_M),
            other => Err(format!(
                "unsupported quantization '{other}' (expected one of: F16, Q8_0, Q6_K, Q4_K_M, Q3_K_M)"
            )),
        }
    }
}

/// KV cache storage precision (`llama.cpp` `-ctk` / `-ctv` flags).
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum KvCacheDtype {
    /// 16-bit floating-point KV cache (`2.0` bytes/element; `llama.cpp` default and LPR v1.0 standard).
    #[default]
    F16,
    /// 8-bit block-quantized KV cache (`34 / 32 = 1.0625` bytes/element from `block_q8_0`).
    Q8_0,
    /// 4-bit block-quantized KV cache (`18 / 32 = 0.5625` bytes/element from `block_q4_0`).
    Q4_0,
}

impl KvCacheDtype {
    /// All supported KV cache precision formats ordered from highest to lowest precision.
    pub const ALL: [Self; 3] = [Self::F16, Self::Q8_0, Self::Q4_0];

    /// Exact bytes stored per KV tensor element (verified from `ggml-common.h` §2.1).
    #[must_use]
    pub const fn bytes_per_element(self) -> f64 {
        match self {
            Self::F16 => 2.0,
            Self::Q8_0 => 34.0 / 32.0, // 1.0625
            Self::Q4_0 => 18.0 / 32.0, // 0.5625
        }
    }

    /// Ratio relative to FP16 (`1.0` for `F16`, `0.53125` for `Q8_0`, `0.28125` for `Q4_0`).
    #[must_use]
    pub const fn ratio_vs_f16(self) -> f64 {
        self.bytes_per_element() / 2.0
    }

    /// Canonical `llama.cpp` flag identifier (`f16`, `q8_0`, `q4_0`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }
}

impl fmt::Display for KvCacheDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KvCacheDtype {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "F16" | "FP16" | "BF16" => Ok(Self::F16),
            "Q8_0" | "Q8" => Ok(Self::Q8_0),
            "Q4_0" | "Q4" => Ok(Self::Q4_0),
            other => Err(format!(
                "unsupported KV cache quantization '{other}' (expected one of: F16, Q8_0, Q4_0)"
            )),
        }
    }
}

/// Safely converts a non-negative floating-point byte quantity to `u64` without NaN/Inf/overflow UB.
#[inline]
pub(crate) fn f64_to_u64_bytes(value: f64) -> u64 {
    if !value.is_finite() || value <= 0.0 {
        0
    } else if value >= (u64::MAX as f64) {
        u64::MAX
    } else {
        value.round() as u64
    }
}
