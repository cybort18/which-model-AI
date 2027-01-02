## Summary

Briefly describe what this pull request changes and why.

## Verification Checklist

- [ ] `cargo fmt --all -- --check` passes.
- [ ] `cargo clippy --all-targets --locked -- -D warnings` passes (and `--no-default-features` on Linux).
- [ ] `RUSTFLAGS='-D warnings' cargo test --locked` passes with zero warnings (and `--no-default-features` on Linux).
- [ ] `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps --locked` passes with zero warnings.
- [ ] `python -B -m py_compile scripts/sync_models.py tools/calibrate/calibrate.py` passes (if Python scripts changed).
- [ ] `python -B scripts/sync_models.py --self-test` and `python -B scripts/sync_models.py --check --offline` pass (if `data/models.json` or scripts changed).
- [ ] `python -B tools/calibrate/calibrate.py --self-test` passes (if calibration harness changed).
- [ ] `scripts/run.ps1` parses cleanly with zero PowerShell syntax errors and `sh -n scripts/run.sh && bash -n scripts/run.sh` passes (if runners changed).
- [ ] Release builds stay under 8 MB: Windows embeds PE `VERSIONINFO` metadata; Linux `musl` stays statically linked with zero shared library deps (if `src/`, `build.rs`, or `Cargo.toml` changed).
- [ ] Any formula, bitrate, model field, or calibration change cites primary sources.
- [ ] Documentation and CLI output remain plain English with no emojis.

## Licensing

By submitting this pull request, I confirm that my contribution is licensed under the Apache License 2.0.
