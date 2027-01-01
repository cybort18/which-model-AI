//! Presentation layer: minimalist plain-English terminal reporting ([`terminal`]) and
//! versioned stable machine-readable JSON output ([`json`]).

pub mod json;
pub mod terminal;

#[cfg(test)]
mod tests;
