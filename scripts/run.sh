#!/usr/bin/env sh
set -eu

REPO_SLUG="cybort18/which-model-AI"
CHECKSUMS_NAME="SHA256SUMS.txt"
BASE_URL="https://github.com/${REPO_SLUG}/releases/latest/download"

TEMP_DIR=""

cleanup() {
    if [ -n "$TEMP_DIR" ] && [ -d "$TEMP_DIR" ]; then
        rm -rf "$TEMP_DIR"
        if [ ! -d "$TEMP_DIR" ]; then
            printf '%s\n' '[Cleanup] Temporary files removed. Zero footprint left on disk.' >&2
        else
            printf '%s\n' "[Cleanup] Warning: Could not remove temporary directory: $TEMP_DIR" >&2
        fi
    fi
}

trap cleanup EXIT INT TERM

print_usage() {
    cat <<'EOF'
Zero-footprint ephemeral Linux x86_64 runner for which-model-ai.

Usage:
  curl -fsSL https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.sh | sh
  curl -fsSL https://raw.githubusercontent.com/cybort18/which-model-AI/main/scripts/run.sh | sh -s -- --quick --explain
  WHICH_MODEL_AI_ARGS="--quick --explain" sh scripts/run.sh
  sh scripts/run.sh [RUNNER_OPTIONS] [-- BINARY_ARGS...]

Runner options:
  --local-binary <PATH>     Path to a local which-model-ai Linux binary (requires --local-checksums).
  --local-checksums <PATH>  Path to a local SHA256SUMS.txt manifest (requires --local-binary).
  --cpu-only                Force the static musl CPU-only binary (which-model-ai-linux-x86_64-musl).
  -h, --help                Show this runner help (pass '-- --help' to view which-model-ai CLI help).

Environment variables:
  WHICH_MODEL_AI_VARIANT    auto (default) | musl | cpu | vulkan
  WHICH_MODEL_AI_ARGS       Default binary CLI flags passed to which-model-ai when no trailing args are given (use WHICH_MODEL_AI_VARIANT to choose musl/vulkan).
EOF
}

die() {
    printf '[Error] %s\n' "$1" >&2
    exit 1
}

LOCAL_BINARY=""
LOCAL_CHECKSUMS=""
FORCE_CPU_ONLY=0
FORWARD_ALL=0

# Parse runner-specific options; once '--' or an unknown flag is seen, forward remaining args.
while [ $# -gt 0 ]; do
    if [ "$FORWARD_ALL" -eq 1 ]; then
        break
    fi
    case "$1" in
        --)
            shift
            FORWARD_ALL=1
            break
            ;;
        --local-binary)
            [ $# -ge 2 ] || die "--local-binary requires a file path."
            LOCAL_BINARY="$2"
            shift 2
            ;;
        --local-binary=*)
            LOCAL_BINARY="${1#*=}"
            shift
            ;;
        --local-checksums)
            [ $# -ge 2 ] || die "--local-checksums requires a file path."
            LOCAL_CHECKSUMS="$2"
            shift 2
            ;;
        --local-checksums=*)
            LOCAL_CHECKSUMS="${1#*=}"
            shift
            ;;
        --cpu-only)
            FORCE_CPU_ONLY=1
            shift
            ;;
        -h|--help)
            print_usage
            exit 0
            ;;
        *)
            break
            ;;
    esac
done

OS_NAME=$(uname -s 2>/dev/null || printf 'unknown')
ARCH_NAME=$(uname -m 2>/dev/null || printf 'unknown')
if [ "$OS_NAME" != "Linux" ] || [ "$ARCH_NAME" != "x86_64" ]; then
    die "which-model-ai Linux runner requires Linux x86_64; detected ${OS_NAME} ${ARCH_NAME}."
fi

# If no explicit trailing args were passed, fall back to WHICH_MODEL_AI_ARGS safely under set -eu.
if [ $# -eq 0 ] && [ -n "${WHICH_MODEL_AI_ARGS:-}" ]; then
    set -f
    # shellcheck disable=SC2086
    set -- ${WHICH_MODEL_AI_ARGS:-}
    set +f
fi

if [ -n "$LOCAL_BINARY" ] || [ -n "$LOCAL_CHECKSUMS" ]; then
    if [ -z "$LOCAL_BINARY" ] || [ -z "$LOCAL_CHECKSUMS" ]; then
        die "Both --local-binary and --local-checksums must be provided together so SHA-256 verification is never skipped."
    fi
    [ -f "$LOCAL_BINARY" ] || die "Local binary not found: $LOCAL_BINARY"
    [ -f "$LOCAL_CHECKSUMS" ] || die "Local checksums file not found: $LOCAL_CHECKSUMS"
fi

# Detect if --device cpu / --device=cpu is requested in the forwarded arguments.
REQUESTED_CPU_DEVICE=0
if [ $# -gt 0 ]; then
    PREV_WAS_DEVICE=0
    for arg in "$@"; do
        if [ "$PREV_WAS_DEVICE" -eq 1 ]; then
            case "$arg" in
                cpu|CPU) REQUESTED_CPU_DEVICE=1 ;;
            esac
            PREV_WAS_DEVICE=0
            continue
        fi
        case "$arg" in
            --device)
                PREV_WAS_DEVICE=1
                ;;
            --device=cpu|--device=CPU)
                REQUESTED_CPU_DEVICE=1
                ;;
        esac
    done
fi

has_libvulkan() {
    if PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null | grep -q 'libvulkan\.so\.1'; then
        return 0
    fi
    for p in \
        /usr/lib/x86_64-linux-gnu/libvulkan.so.1* \
        /lib/x86_64-linux-gnu/libvulkan.so.1* \
        /usr/lib64/libvulkan.so.1* \
        /usr/lib/libvulkan.so.1* \
        /lib64/libvulkan.so.1* \
        /lib/libvulkan.so.1*
    do
        if [ -e "$p" ]; then
            return 0
        fi
    done
    return 1
}

has_gpu_device_nodes() {
    for dev in /dev/dri/renderD* /dev/nvidia*; do
        if [ -e "$dev" ]; then
            return 0
        fi
    done
    return 1
}

is_musl_or_old_glibc() {
    if [ ! -e /lib64/ld-linux-x86-64.so.2 ]; then
        return 0
    fi
    ldd_out=$(ldd --version 2>&1 || true)
    if printf '%s\n' "$ldd_out" | grep -qi 'musl'; then
        return 0
    fi
    if printf '%s\n' "$ldd_out" | grep -qiE 'glibc|gnu libc'; then
        glibc_ver=$(printf '%s\n' "$ldd_out" | sed -n '1s/.*[[:space:]]\([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')
        if [ -n "$glibc_ver" ]; then
            glibc_major="${glibc_ver%%.*}"
            glibc_minor="${glibc_ver#*.}"
            if [ "$glibc_major" -lt 2 ] || { [ "$glibc_major" -eq 2 ] && [ "$glibc_minor" -lt 35 ]; }; then
                return 0
            fi
        fi
    fi
    return 1
}

VARIANT="${WHICH_MODEL_AI_VARIANT:-auto}"
case "$VARIANT" in
    musl|cpu)
        ASSET_NAME="which-model-ai-linux-x86_64-musl"
        ;;
    vulkan)
        ASSET_NAME="which-model-ai-linux-x86_64"
        ;;
    auto)
        if [ "$FORCE_CPU_ONLY" -eq 1 ] || [ "$REQUESTED_CPU_DEVICE" -eq 1 ]; then
            ASSET_NAME="which-model-ai-linux-x86_64-musl"
        elif is_musl_or_old_glibc; then
            ASSET_NAME="which-model-ai-linux-x86_64-musl"
        elif has_libvulkan && has_gpu_device_nodes; then
            ASSET_NAME="which-model-ai-linux-x86_64"
        else
            ASSET_NAME="which-model-ai-linux-x86_64-musl"
        fi
        ;;
    *)
        die "Invalid WHICH_MODEL_AI_VARIANT '${VARIANT}': expected auto, musl, cpu, or vulkan."
        ;;
esac

if [ -n "$LOCAL_BINARY" ] && [ "$FORCE_CPU_ONLY" -eq 0 ] && [ "$VARIANT" = "auto" ]; then
    local_base=$(basename "$LOCAL_BINARY")
    case "$local_base" in
        which-model-ai-linux-x86_64|which-model-ai-linux-x86_64-musl)
            ASSET_NAME="$local_base"
            ;;
    esac
fi

download_file() {
    url="$1"
    dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --proto '=https' --tlsv1.2 "$url" -o "$dest" || die "Failed to download ${url} with curl."
    elif command -v wget >/dev/null 2>&1; then
        wget --https-only --secure-protocol=TLSv1_2 -qO "$dest" "$url" || die "Failed to download ${url} with wget."
    else
        die "Neither curl nor wget is installed; cannot download release artifacts."
    fi
}

compute_sha256() {
    file_path="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file_path" | awk '{print tolower($1)}'
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 "$file_path" | awk '{print tolower($NF)}'
    else
        die "Neither sha256sum nor openssl is available to verify SHA-256 checksums."
    fi
}

TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/which-model-ai.XXXXXX")
BIN_PATH="${TEMP_DIR}/${ASSET_NAME}"
CHECKSUMS_PATH="${TEMP_DIR}/${CHECKSUMS_NAME}"

MATCH_LOCAL=""
if [ -n "$LOCAL_BINARY" ]; then
    cp "$LOCAL_BINARY" "$BIN_PATH"
    cp "$LOCAL_CHECKSUMS" "$CHECKSUMS_PATH"
    MATCH_LOCAL=$(basename "$LOCAL_BINARY")
    printf '[Fetch] Loaded local binary and checksums into temporary staging directory.\n' >&2
else
    printf '[Fetch] Downloading %s and %s from %s...\n' "$ASSET_NAME" "$CHECKSUMS_NAME" "$REPO_SLUG" >&2
    download_file "${BASE_URL}/${CHECKSUMS_NAME}" "$CHECKSUMS_PATH"
    download_file "${BASE_URL}/${ASSET_NAME}" "$BIN_PATH"
fi

EXPECTED_HASH=$(LC_ALL=C awk -v asset="$ASSET_NAME" -v local_name="$MATCH_LOCAL" '
    {
        gsub(/\r$/, "", $0)
        if (NR == 1 && substr($0, 1, 3) == "\357\273\277") {
            $0 = substr($0, 4)
        }
        sub(/^[[:space:]]+/, "", $0)
        if ($0 == "" || substr($0, 1, 1) == "#") next
        hash = substr($0, 1, 64)
        sep = substr($0, 65, 1)
        if (length(hash) == 64 && hash ~ /^[0-9a-fA-F]+$/ && (sep == " " || sep == "\t")) {
            rest = substr($0, 65)
            sub(/^[[:space:]]*\*?/, "", rest)
            sub(/[[:space:]]*$/, "", rest)
            n = split(rest, parts, "/")
            fname = parts[n]
            if (local_name != "" && fname == local_name && local_hash == "") {
                local_hash = tolower(hash)
            } else if (fname == asset && asset_hash == "") {
                asset_hash = tolower(hash)
            }
        }
    }
    END {
        if (local_hash != "") {
            print local_hash
        } else if (asset_hash != "") {
            print asset_hash
        }
    }
' "$CHECKSUMS_PATH")

if [ -z "$EXPECTED_HASH" ]; then
    die "No matching SHA-256 entry for '${ASSET_NAME}' found in ${CHECKSUMS_NAME}. Refusing to execute."
fi

COMPUTED_HASH=$(compute_sha256 "$BIN_PATH")
printf '[Verify] Expected SHA-256: %s\n' "$EXPECTED_HASH" >&2
printf '[Verify] Computed SHA-256: %s\n' "$COMPUTED_HASH" >&2

if [ "$COMPUTED_HASH" != "$EXPECTED_HASH" ]; then
    die "SHA-256 mismatch! Refusing to execute unverified binary."
fi
printf '[Verify] SHA-256 checksum verified.\n' >&2

chmod 700 "$BIN_PATH"

rc=0
"$BIN_PATH" "$@" || rc=$?
exit "$rc"
