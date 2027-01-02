//! Embeds Windows PE `VERSIONINFO` metadata into `which-model-ai.exe` on `windows-msvc` builds
//! using the Windows SDK resource compiler (`rc.exe`) with zero external build dependencies.
//!
//! Numeric resource flags are verified directly from Windows SDK `10.0.19041.0\um\verrsrc.h`
//! so `rc.exe` does not depend on `INCLUDE` search paths resolving `<winver.h>`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const VS_FFI_FILEFLAGSMASK: u32 = 0x0000_003F;
const VS_FF_DEBUG: u32 = 0x0000_0001;
const VS_FF_PRERELEASE: u32 = 0x0000_0002;
const VOS_NT_WINDOWS32: u32 = 0x0004_0004;
const VFT_APP: u32 = 0x0000_0001;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-env-changed=RC");
    println!("cargo:rerun-if-env-changed=PROFILE");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_OS");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_ENV");
    println!("cargo:rerun-if-env-changed=CARGO_CFG_TARGET_ARCH");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os != "windows" || target_env != "msvc" {
        return;
    }

    let Some(rc_exe) = find_rc_exe() else {
        if cfg!(target_os = "windows") {
            panic!(
                "Could not locate Windows SDK resource compiler (rc.exe). \
                 Install the Windows 10/11 SDK or set the RC environment variable."
            );
        } else {
            println!(
                "cargo:warning=rc.exe not found while cross-compiling for windows-msvc; \
                 Windows PE VERSIONINFO metadata was not embedded."
            );
            return;
        }
    };

    let major = parse_version_part("CARGO_PKG_VERSION_MAJOR");
    let minor = parse_version_part("CARGO_PKG_VERSION_MINOR");
    let patch = parse_version_part("CARGO_PKG_VERSION_PATCH");
    let pre = env::var("CARGO_PKG_VERSION_PRE").unwrap_or_default();
    let profile = env::var("PROFILE").unwrap_or_default();

    let mut file_flags = 0u32;
    if profile == "debug" {
        file_flags |= VS_FF_DEBUG;
    }
    if !pre.is_empty() {
        file_flags |= VS_FF_PRERELEASE;
    }

    let pkg_name = env::var("CARGO_PKG_NAME").unwrap_or_else(|_| "which-model-ai".to_owned());
    let pkg_version =
        env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| format!("{major}.{minor}.{patch}"));
    let file_version = format!("{major}.{minor}.{patch}.0");
    let description = env::var("CARGO_PKG_DESCRIPTION").unwrap_or_else(|_| {
        "Hardware-grounded local LLM estimator and LPR v1.0 roofline benchmark CLI".to_owned()
    });
    let repository = env::var("CARGO_PKG_REPOSITORY")
        .unwrap_or_else(|_| "https://github.com/cybort18/which-model-AI".to_owned());
    let original_filename = format!("{pkg_name}.exe");

    let rc_content = format!(
        "1 VERSIONINFO\n\
FILEVERSION {major},{minor},{patch},0\n\
PRODUCTVERSION {major},{minor},{patch},0\n\
FILEFLAGSMASK 0x{mask:08X}L\n\
FILEFLAGS 0x{file_flags:08X}L\n\
FILEOS 0x{file_os:08X}L\n\
FILETYPE 0x{file_type:08X}L\n\
FILESUBTYPE 0x00000000L\n\
BEGIN\n\
    BLOCK \"StringFileInfo\"\n\
    BEGIN\n\
        BLOCK \"040904B0\"\n\
        BEGIN\n\
            VALUE \"CompanyName\", \"{company}\\0\"\n\
            VALUE \"FileDescription\", \"{description}\\0\"\n\
            VALUE \"FileVersion\", \"{file_version}\\0\"\n\
            VALUE \"InternalName\", \"{internal_name}\\0\"\n\
            VALUE \"LegalCopyright\", \"{copyright}\\0\"\n\
            VALUE \"OriginalFilename\", \"{original_filename}\\0\"\n\
            VALUE \"ProductName\", \"{product_name}\\0\"\n\
            VALUE \"ProductVersion\", \"{product_version}\\0\"\n\
            VALUE \"Comments\", \"{comments}\\0\"\n\
        END\n\
    END\n\
    BLOCK \"VarFileInfo\"\n\
    BEGIN\n\
        VALUE \"Translation\", 0x0409, 1200\n\
    END\n\
END\n",
        mask = VS_FFI_FILEFLAGSMASK,
        file_os = VOS_NT_WINDOWS32,
        file_type = VFT_APP,
        company = escape_rc_string("cybort18"),
        description = escape_rc_string(&description),
        file_version = escape_rc_string(&file_version),
        internal_name = escape_rc_string(&pkg_name),
        copyright = escape_rc_string("Copyright 2026 cybort18 / which-model-ai contributors"),
        original_filename = escape_rc_string(&original_filename),
        product_name = escape_rc_string(&pkg_name),
        product_version = escape_rc_string(&pkg_version),
        comments = escape_rc_string(&repository),
    );

    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set by Cargo"));
    let rc_path = out_dir.join("version_info.rc");
    let res_path = out_dir.join("version_info.res");

    fs::write(&rc_path, rc_content)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", rc_path.display()));

    let output = Command::new(&rc_exe)
        .arg("/nologo")
        .arg("/fo")
        .arg(&res_path)
        .arg(&rc_path)
        .output()
        .unwrap_or_else(|e| panic!("failed to invoke {}: {e}", rc_exe.display()));

    if !output.status.success() {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        panic!(
            "rc.exe failed with status {}\nexecutable: {}\nstdout: {}\nstderr: {}",
            output.status,
            rc_exe.display(),
            stdout.trim(),
            stderr.trim()
        );
    }

    if !res_path.is_file() {
        panic!(
            "rc.exe reported success but did not produce {}",
            res_path.display()
        );
    }

    // Attach VERSIONINFO strictly to binary targets (`which-model-ai.exe`), not libs or unit tests.
    println!("cargo:rustc-link-arg-bins={}", res_path.display());
}

fn parse_version_part(var_name: &str) -> u16 {
    let raw = env::var(var_name).unwrap_or_default();
    if raw.is_empty() {
        return 0;
    }
    raw.parse::<u16>()
        .unwrap_or_else(|e| panic!("invalid {var_name}={raw:?} for Windows VERSIONINFO: {e}"))
}

fn escape_rc_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\"\""),
            '\r' | '\n' | '\0' => out.push(' '),
            c if c.is_ascii() => out.push(c),
            _ => out.push('?'),
        }
    }
    out
}

fn find_rc_exe() -> Option<PathBuf> {
    if let Some(rc_override) = env::var_os("RC")
        && !rc_override.is_empty()
    {
        let path = PathBuf::from(rc_override);
        if let Some(found) = find_on_path(&path) {
            return Some(found);
        }
    }

    if let Some(on_path) = find_on_path(Path::new("rc.exe")) {
        return Some(on_path);
    }

    // rc.exe executes on the build host, so prefer host architecture binaries.
    let arch_order: &[&str] = if cfg!(target_arch = "x86_64") {
        &["x64", "x86"]
    } else if cfg!(target_arch = "aarch64") {
        &["arm64", "x64", "x86"]
    } else {
        &["x86", "x64"]
    };

    let mut roots = Vec::new();
    for env_key in ["ProgramFiles(x86)", "ProgramFiles"] {
        if let Some(val) = env::var_os(env_key) {
            roots.push(
                PathBuf::from(val)
                    .join("Windows Kits")
                    .join("10")
                    .join("bin"),
            );
        }
    }
    if roots.is_empty() {
        roots.push(PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin"));
        roots.push(PathBuf::from(r"C:\Program Files\Windows Kits\10\bin"));
    }

    let mut candidates: Vec<(Vec<u32>, usize, PathBuf)> = Vec::new();
    for root in roots {
        let Ok(entries) = fs::read_dir(&root) else {
            continue;
        };
        for entry in entries.flatten() {
            let dir_path = entry.path();
            if !dir_path.is_dir() {
                continue;
            }
            let dir_name = entry.file_name();
            let Some(version_key) = parse_sdk_version(&dir_name.to_string_lossy()) else {
                continue;
            };
            for (rank, arch) in arch_order.iter().enumerate() {
                let candidate = dir_path.join(arch).join("rc.exe");
                if candidate.is_file() {
                    candidates.push((version_key.clone(), rank, candidate));
                }
            }
        }
    }

    // Highest SDK version first; for equal versions, prefer host architecture rank.
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    candidates.into_iter().next().map(|(_, _, path)| path)
}

fn find_on_path(binary: &Path) -> Option<PathBuf> {
    if binary.is_absolute() || binary.components().count() > 1 {
        return binary.is_file().then(|| binary.to_path_buf());
    }
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn parse_sdk_version(name: &str) -> Option<Vec<u32>> {
    let mut parts = Vec::new();
    for seg in name.split('.') {
        if seg.is_empty() || !seg.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        parts.push(seg.parse::<u32>().ok()?);
    }
    (!parts.is_empty()).then_some(parts)
}
