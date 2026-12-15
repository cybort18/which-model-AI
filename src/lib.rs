//! `which-model-ai`: Hardware-grounded local LLM performance estimator and LPR v1.0 engine.
//!
//! Architecture strictly separates OS-specific hardware discovery & micro-benchmarking
//! ([`platform`], [`mod@bench`]) from the pure OS-agnostic Roofline & LPR mathematical engine
//! ([`engine`]), verified open-weight model registry ([`registry`]), CLI parser ([`cli`]),
//! and terminal/JSON presentation layer ([`output`]).

pub mod bench;
pub mod cli;
pub mod engine;
pub mod output;
pub mod platform;
pub mod registry;
