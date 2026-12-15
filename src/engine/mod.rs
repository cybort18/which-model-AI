//! Pure, OS-agnostic Roofline performance modeling and LPR v1.0 rating engine.
//!
//! Every quantization bitrate, KV cache equation, runtime overhead curve, and empirical
//! efficiency coefficient in this module is grounded directly in `docs/research_models_and_math.md`
//! and `docs/research_windows_hw.md`.

pub mod lpr;
pub mod quant;
pub mod roofline;

#[cfg(test)]
mod tests;
