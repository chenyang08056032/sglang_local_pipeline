#!/bin/bash
# Ensure the python-importable sglang package has
# sglang/srt/rust_extensions/_server*.so before tests that need the Rust server
# extension run. Invoked by the local pipeline only when a selected suite asks
# for it (auto-detected by scanning the suite source).
#
# Build once, then cache the .so under RUST_EXT_CACHE_ROOT (the pipeline passes
# <workspace>/npu-pkgs/rust, so a shared workspace lets every node reuse it;
# standalone runs fall back to /root/.cache/.cache/npu-pkgs/rust).
#
# Environment:
#   RUST_EXT_CACHE_ROOT    cache root (default: /root/.cache/.cache/npu-pkgs/rust;
#                          pipeline passes <workspace>/npu-pkgs/rust explicitly)
#   RUST_EXT_CACHE_KEY     cache namespace (pipeline passes a hash of the image)
#   PREBUILT_RUST_EXT_DIR  fallback cache root when RUST_EXT_CACHE_ROOT is unset
#   CA_BUNDLE_PATH         combined CA bundle for proxy TLS (default: /tmp/npu-ca-bundle.pem)
#   BOOTSTRAP_PROXY        explicitly set to override/disable proxy for downloads
#   RUST_TOOLCHAIN         toolchain channel (default: rust/rust-toolchain.toml)
#   FORCE_REBUILD=1        ignore existing/cached .so and rebuild
#   CARGO_TARGET_DIR       cargo target dir (default: /var/tmp/sglang_rust_target)

set -euo pipefail

log() { echo "[rust-server-ext] $*"; }

if [ -n "${BOOTSTRAP_PROXY+x}" ]; then
    if [ -n "${BOOTSTRAP_PROXY}" ]; then
        export http_proxy="${BOOTSTRAP_PROXY}"
        export https_proxy="${BOOTSTRAP_PROXY}"
    else
        unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY || true
    fi
fi
PROXY="${https_proxy:-${http_proxy:-}}"

TARGET_EXT_DIR="$(python3 -c 'import sglang, pathlib; print(pathlib.Path(sglang.__file__).resolve().parent / "srt" / "rust_extensions")')"
log "target ext dir: ${TARGET_EXT_DIR}"

CACHE_ROOT="${RUST_EXT_CACHE_ROOT:-${PREBUILT_RUST_EXT_DIR:-/root/.cache/.cache/npu-pkgs/rust}}"

if [ "${FORCE_REBUILD:-0}" != "1" ] && compgen -G "${TARGET_EXT_DIR}/_server*.so" >/dev/null; then
    log "extension already present; nothing to do"
    exit 0
fi

# Build strictly from the source tree backing the runtime `import sglang`;
# never compile from the mounted sglang checkout at another path.
IMPORTED_PYTHON_DIR="$(python3 -c 'import sglang, pathlib; print(pathlib.Path(sglang.__file__).resolve().parents[1])')"
IMPORTED_REPO_DIR="$(cd "${IMPORTED_PYTHON_DIR}/.." && pwd)"
if [ ! -f "${IMPORTED_PYTHON_DIR}/setup.py" ] || [ ! -d "${IMPORTED_REPO_DIR}/rust" ]; then
    echo "ERROR: imported sglang (${IMPORTED_PYTHON_DIR}) has no source checkout with setup.py and ../rust; cannot build _server extension" >&2
    exit 1
fi
BUILD_PYTHON_DIR="${IMPORTED_PYTHON_DIR}"
log "build python dir: ${BUILD_PYTHON_DIR}"

# Fingerprint the source actually present in this container (Rust sources,
# Cargo manifests/lock, Python loader/server glue, Python ABI) so a cache
# entry built from an older image/source is never reused after the image or
# code changes, even when the tag stays the same.
SOURCE_FINGERPRINT="$(
    cd "${IMPORTED_REPO_DIR}" &&
    {
        python3 -c 'import sysconfig; print("abi:" + str(sysconfig.get_config_var("EXT_SUFFIX")))'
        echo "py:$(python3 --version 2>&1)"
        echo "glibc:$(ldd --version 2>/dev/null | head -n 1)"
        [ -f /etc/os-release ] && grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release || true
        { find rust proto python/sglang/srt/rust_server \
            python/sglang/srt/rust_extensions python/setup.py \
            \( -name target -o -name .git \) -prune -o \
            -type f \( -name '*.rs' -o -name '*.proto' -o -name 'Cargo.toml' \
            -o -name 'Cargo.lock' -o -name 'rust-toolchain.toml' \
            -o -name 'server.py' -o -name 'loader.py' -o -name 'setup.py' \) \
            -print 2>/dev/null || true; } | sort | while IFS= read -r f; do
                sha256sum "$f"
            done
    } | sha256sum | awk '{print substr($1, 1, 16)}'
)"
log "source fingerprint: ${SOURCE_FINGERPRINT}"
CACHE_DIR="${CACHE_ROOT}/${RUST_EXT_CACHE_KEY:-default}/${SOURCE_FINGERPRINT}"

if [ "${FORCE_REBUILD:-0}" != "1" ] && compgen -G "${CACHE_DIR}/_server*.so" >/dev/null; then
    mkdir -p "${TARGET_EXT_DIR}"
    for f in "${CACHE_DIR}"/_server*.so; do
        cp -f "$f" "${TARGET_EXT_DIR}/$(basename "$f")"
    done
    log "restored from cache: ${CACHE_DIR}"
    ls -l "${TARGET_EXT_DIR}"/_server*.so
    exit 0
fi

# 1. protoc
if ! command -v protoc >/dev/null 2>&1; then
    echo "ERROR: protoc not found in PATH (needed to build the Rust extension)" >&2
    exit 1
fi

# 2. Proxy CA bundle (only needed when an intercepting HTTP proxy is configured)
CA_BUNDLE_PATH="${CA_BUNDLE_PATH:-/tmp/npu-ca-bundle.pem}"

ensure_ca_bundle() {
    if [ -s "${CA_BUNDLE_PATH}" ] || [ -z "${PROXY}" ]; then
        return 0
    fi
    local proxy_host_port="${PROXY#*://}"
    proxy_host_port="${proxy_host_port%%/*}"
    log "building CA bundle ${CA_BUNDLE_PATH} from proxy ${proxy_host_port}"
    local chain
    chain="$(mktemp)"
    if openssl s_client -proxy "${proxy_host_port}" \
        -connect rsproxy.cn:443 -servername rsproxy.cn -showcerts \
        </dev/null 2>/dev/null \
        | awk '/BEGIN CERTIFICATE/,/END CERTIFICATE/' >"${chain}" \
        && [ -s "${chain}" ]; then
        cat "$(python3 -c 'import certifi; print(certifi.where())')" "${chain}" \
            >"${CA_BUNDLE_PATH}"
    fi
    rm -f "${chain}"
}

use_ca_bundle() {
    if [ -s "${CA_BUNDLE_PATH}" ]; then
        export CURL_CA_BUNDLE="${CA_BUNDLE_PATH}"
        export SSL_CERT_FILE="${CA_BUNDLE_PATH}"
        export CARGO_HTTP_CAINFO="${CA_BUNDLE_PATH}"
    fi
}

ensure_ca_bundle
use_ca_bundle

# 3. setuptools-rust (setup.py build_rust hook)
if ! python3 -c "import setuptools_rust, setuptools_scm" >/dev/null 2>&1; then
    log "installing setuptools-rust and setuptools-scm"
    python3 -m pip install -q "setuptools-rust>=1.11" "setuptools-scm>=8.0"
fi

# 4. Rust toolchain
export PATH="${HOME}/.cargo/bin:${PATH}"
if ! command -v cargo >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
    case "$(uname -m)" in
    aarch64 | arm64) RUST_TARGET=aarch64-unknown-linux-gnu ;;
    x86_64 | amd64) RUST_TARGET=x86_64-unknown-linux-gnu ;;
    *)
        echo "ERROR: unsupported architecture $(uname -m)" >&2
        exit 1
        ;;
    esac
    RUST_TOOLCHAIN="${RUST_TOOLCHAIN:-}"
    if [ -z "${RUST_TOOLCHAIN}" ]; then
        rust_tc_file="${BUILD_PYTHON_DIR}/../rust/rust-toolchain.toml"
        RUST_TOOLCHAIN="$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "${rust_tc_file}" 2>/dev/null || true)"
        RUST_TOOLCHAIN="${RUST_TOOLCHAIN:-stable}"
    fi
    export RUSTUP_DIST_SERVER="${RUSTUP_DIST_SERVER:-https://rsproxy.cn}"
    export RUSTUP_UPDATE_ROOT="${RUSTUP_UPDATE_ROOT:-https://rsproxy.cn/rustup}"
    log "installing Rust ${RUST_TOOLCHAIN} for ${RUST_TARGET}"
    rustup_dir="$(mktemp -d)"
    if ! curl -fL --retry 3 -o "${rustup_dir}/rustup-init" \
        "${RUSTUP_UPDATE_ROOT}/dist/${RUST_TARGET}/rustup-init"; then
        log "TLS download failed; retrying with insecure curl bootstrap"
        curl -k -fL --retry 3 -o "${rustup_dir}/rustup-init" \
            "${RUSTUP_UPDATE_ROOT}/dist/${RUST_TARGET}/rustup-init"
        curlwrap="$(mktemp -d)"
        printf '#!/bin/sh\nexec /usr/bin/curl -k "$@"\n' >"${curlwrap}/curl"
        chmod +x "${curlwrap}/curl"
        export PATH="${curlwrap}:${PATH}"
    fi
    chmod +x "${rustup_dir}/rustup-init"
    RUSTUP_USE_CURL=1 "${rustup_dir}/rustup-init" -y \
        --default-toolchain "${RUST_TOOLCHAIN}" \
        --profile minimal --no-modify-path
    rm -rf "${rustup_dir}"
    export PATH="${HOME}/.cargo/bin:${PATH}"
fi
log "Rust ready: $(cargo --version), $(rustc --version)"

# 5. crates mirror (container is fresh each run; only write when missing)
CARGO_CONFIG="${HOME}/.cargo/config.toml"
if [ ! -f "${CARGO_CONFIG}" ]; then
    log "writing crates mirror config to ${CARGO_CONFIG}"
    mkdir -p "${HOME}/.cargo"
    cat >"${CARGO_CONFIG}" <<'EOF'
[source.crates-io]
replace-with = "rsproxy-sparse"

[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"

[net]
git-fetch-with-cli = true
EOF
elif ! grep -q "rsproxy.cn" "${CARGO_CONFIG}"; then
    log "WARNING: ${CARGO_CONFIG} exists without a crates mirror; leaving it unchanged"
fi
use_ca_bundle

# 6. Build the _server extension in place inside the build checkout
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/var/tmp/sglang_rust_target}"
log "building _server extension (this can take several minutes)"
(cd "${BUILD_PYTHON_DIR}" && SGLANG_BUILD_RUST_EXTS=server python3 setup.py build_rust --inplace)

BUILD_EXT_DIR="${BUILD_PYTHON_DIR}/sglang/srt/rust_extensions"
if ! compgen -G "${BUILD_EXT_DIR}/_server*.so" >/dev/null; then
    echo "ERROR: build finished but no _server*.so found in ${BUILD_EXT_DIR}" >&2
    exit 1
fi

# 7. Install into the runtime sglang package + persist to cache
mkdir -p "${TARGET_EXT_DIR}" "${CACHE_DIR}"
SAME_EXT_DIR=0
if [ "$(cd "${BUILD_EXT_DIR}" && pwd -P)" = "$(cd "${TARGET_EXT_DIR}" && pwd -P)" ]; then
    SAME_EXT_DIR=1
fi
for f in "${BUILD_EXT_DIR}"/_server*.so; do
    base="$(basename "$f")"
    if [ "${SAME_EXT_DIR}" != "1" ]; then
        cp -f "$f" "${TARGET_EXT_DIR}/${base}"
    fi
    tmp="${CACHE_DIR}/.${base}.tmp.$$"
    cp -f "$f" "${tmp}"
    mv -f "${tmp}" "${CACHE_DIR}/${base}"
done
log "installed and cached:"
ls -l "${TARGET_EXT_DIR}"/_server*.so "${CACHE_DIR}"/_server*.so
