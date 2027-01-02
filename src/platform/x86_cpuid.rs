//! Shared x86/x86_64 `__cpuid` processor brand string and runtime SIMD detection.
//!
//! Used by both Windows and Linux CPU backends so processor branding and ISA flags
//! (`AVX2`, `FMA3`, `AVX-512F`, `AVX-VNNI` / `AVX-512 VNNI`, `NEON`) stay identical across OSes.

/// Runtime SIMD instruction set support detected on the current CPU.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RuntimeSimd {
    pub has_avx2: bool,
    pub has_fma: bool,
    pub has_avx512: bool,
    pub has_vnni: bool,
    pub has_neon: bool,
}

/// Detects runtime SIMD feature flags supported by both the CPU and the OS kernel.
#[must_use]
pub fn detect_runtime_simd() -> RuntimeSimd {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        RuntimeSimd {
            has_avx2: std::arch::is_x86_feature_detected!("avx2"),
            has_fma: std::arch::is_x86_feature_detected!("fma"),
            has_avx512: std::arch::is_x86_feature_detected!("avx512f"),
            has_vnni: std::arch::is_x86_feature_detected!("avx512vnni")
                || std::arch::is_x86_feature_detected!("avxvnni"),
            has_neon: false,
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        RuntimeSimd {
            has_avx2: false,
            has_fma: false,
            has_avx512: false,
            has_vnni: false,
            has_neon: true,
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        RuntimeSimd::default()
    }
}

/// Reads the 48-byte processor brand string directly from x86 `__cpuid(0x80000002..=0x80000004)`.
#[must_use]
pub fn probe_cpu_brand_string() -> String {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::__cpuid;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::__cpuid;

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        let max_ext = __cpuid(0x8000_0000).eax;
        if max_ext >= 0x8000_0004 {
            let mut bytes = [0u8; 48];
            for (i, leaf) in [0x8000_0002u32, 0x8000_0003u32, 0x8000_0004u32]
                .into_iter()
                .enumerate()
            {
                let res = __cpuid(leaf);
                let off = i * 16;
                bytes[off..off + 4].copy_from_slice(&res.eax.to_le_bytes());
                bytes[off + 4..off + 8].copy_from_slice(&res.ebx.to_le_bytes());
                bytes[off + 8..off + 12].copy_from_slice(&res.ecx.to_le_bytes());
                bytes[off + 12..off + 16].copy_from_slice(&res.edx.to_le_bytes());
            }
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            let raw = String::from_utf8_lossy(&bytes[..end]);
            let cleaned: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
            if !cleaned.is_empty() {
                return cleaned;
            }
        }
    }

    "Unknown CPU".to_owned()
}
