# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.3.x` | Yes |
| `< 0.3.0` | No |

Security fixes are released on the latest minor branch and published via GitHub Releases with updated `SHA256SUMS.txt` and build provenance attestations.

## Reporting a Vulnerability

Do not open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately through GitHub Security Advisories:

- https://github.com/cybort18/which-model-AI/security/advisories/new

Please include:
- A clear description of the issue and potential impact.
- Affected version or commit hash, plus OS version/build (Windows build or Linux distro/kernel/glibc) and shell version (PowerShell / POSIX `sh` / `bash`).
- Minimal reproduction steps or proof of concept.

Maintainers will acknowledge reports on the advisory thread, confirm whether the issue is reproducible, and coordinate a fix and disclosure timeline before publishing details.

## Verifying Releases and Ephemeral Runner Safety

`which-model-ai` offers ephemeral one-liners for Windows (`scripts/run.ps1`) and Linux `x86_64` (`scripts/run.sh`) so users can benchmark hardware without leaving files on disk. You do not need to trust `irm | iex` or `curl | sh` blindly:

1. **Inspect before running:**
   ```powershell
   irm https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.ps1 -OutFile run.ps1
   Get-Content .\run.ps1
   .\run.ps1 -Args "--quick --explain"
   ```
   ```sh
   curl -fsSL --proto '=https' --tlsv1.2 https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.sh -o run.sh
   less ./run.sh
   sh ./run.sh -- --quick --explain
   ```
2. **SHA-256 verification:**
   `scripts/run.ps1` downloads `which-model-ai-windows-x86_64.exe` and `SHA256SUMS.txt` over HTTPS (TLS 1.2+); `scripts/run.sh` downloads either `which-model-ai-linux-x86_64-musl` (static CPU-only) or `which-model-ai-linux-x86_64` (glibc + Vulkan GPU) and `SHA256SUMS.txt` over HTTPS (TLS 1.2+). Both scripts print expected and computed SHA-256 digests and refuse execution on any mismatch or missing manifest entry.
3. **Verify GitHub Artifact Attestations (build provenance):**
   Every release binary built by `.github/workflows/release.yml` is signed with GitHub build provenance attestations binding its SHA-256 digest to the exact commit and workflow run. If you have the GitHub CLI (`gh`) installed, verify any downloaded binary independently:
   ```powershell
   gh attestation verify which-model-ai-windows-x86_64.exe `
     --repo cybort18/which-model-AI `
     --signer-workflow cybort18/which-model-AI/.github/workflows/release.yml
   ```
   ```sh
   gh attestation verify which-model-ai-linux-x86_64 \
     --repo cybort18/which-model-AI \
     --signer-workflow cybort18/which-model-AI/.github/workflows/release.yml
   # Or for the static CPU-only VPS binary:
   gh attestation verify which-model-ai-linux-x86_64-musl \
     --repo cybort18/which-model-AI \
     --signer-workflow cybort18/which-model-AI/.github/workflows/release.yml
   ```
4. **Build from source:**
   If you prefer not to run prebuilt executables, clone the repository and build locally with `cargo build --release --locked` (or `--no-default-features` for a pure-CPU Linux VPS build).

## Unsigned Binaries and Windows Defender False Positives

Release executables are currently **not** signed with a commercial Authenticode code-signing certificate. Because freshly released, unsigned Rust CLI binaries have low download prevalence, Microsoft Defender SmartScreen or other antivirus engines may occasionally delay execution or raise a heuristic false positive.

To minimize false positives without hiding behind packers:
- Binaries are built cleanly with no UPX or executable compression.
- Windows PE `VERSIONINFO` metadata (`ProductName`, `FileDescription`, `FileVersion`, `OriginalFilename`, `LegalCopyright`) is embedded via `build.rs` using the Windows SDK resource compiler (`rc.exe`).
- Every tagged release publishes `SHA256SUMS.txt` and GitHub build provenance attestations.
- If a verified release binary is flagged incorrectly by Microsoft Defender, maintainers submit the hash to the Microsoft Security Intelligence false-positive portal: https://www.microsoft.com/en-us/wdsi/filesubmission

## Runtime Security Model

- The `which-model-ai` binary runs strictly in userspace (no root/sudo or Administrator/UAC elevation, no kernel drivers, no registry writes).
- The binary itself makes **zero** network requests and collects **zero** telemetry.
- Only `scripts/run.ps1` (Windows) and `scripts/run.sh` (Linux) contact GitHub over HTTPS (TLS 1.2+) to fetch the release binary and `SHA256SUMS.txt`, then remove their temporary directories on exit, error, or interrupt (`try/finally` on PowerShell; `trap EXIT INT TERM HUP` on POSIX `sh`).
