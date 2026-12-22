#!/usr/bin/env bash
# Build the SDK's Pyodide wheel on the current host.
#
# The open `gdsfactory` extension, for the executable code blocks of the guide.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# `emsdk.sh` sets its own `root`; keep ours distinct.
wasm_repo_root="$(cd "$here/.." && pwd)"
# shellcheck source=./pyodide-emsdk.sh
source "$here/pyodide-emsdk.sh"

export RUSTUP_TOOLCHAIN=1.97.0
export RUSTC_BOOTSTRAP=1
# WASM simd128 enables vector decode paths in gdsf-types and tiny-skia's rasterizer.
export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C target-feature=+simd128"
# CI has no Cargo profile environment; whole-program optimization makes the
# wheel smaller and the wasm code faster than the default multi-unit release.
: "${CARGO_PROFILE_RELEASE_CODEGEN_UNITS:=1}"
: "${CARGO_PROFILE_RELEASE_LTO:=fat}"
: "${CARGO_PROFILE_RELEASE_PANIC:=abort}"
: "${CARGO_PROFILE_RELEASE_STRIP:=symbols}"
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS CARGO_PROFILE_RELEASE_LTO
export CARGO_PROFILE_RELEASE_PANIC CARGO_PROFILE_RELEASE_STRIP

build() {
    local crate="$1"
    cd "$wasm_repo_root/$crate"
    # A stale wheel from an earlier version must not linger in `dist/`: the wasm
    # bundle stages whatever it finds, and a mixed pair once installed an old
    # `gdsfactory` beside a current downstream extension wheel, losing
    # `gdsfactory._context.enter_library` at runtime. Rebuild from a clean slate.
    rm -f dist/*.whl
    case "${OSTYPE:-}" in
        msys*|cygwin*|win32*)
            # pyodide-build's compiler wrappers and PATH composition assume Unix.
            # This abi3 Rust extension can use maturin directly, without Pyodide's
            # cross-build environment or its privileged Windows symlink setup.
            host_python="$(uv python find 3.14)"
            export MATURIN_PYEMSCRIPTEN_PLATFORM_VERSION=2026_0
            export RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C link-arg=-sSIDE_MODULE=2 -C link-arg=-sWASM_BIGINT"
            uv tool run --python 3.14 --from maturin==1.15.0 maturin build \
                --target wasm32-unknown-emscripten --interpreter "$host_python" --out dist
            ;;
        *)
            # Preserve the pinned Unix build frontend and cross-build environment.
            uv tool run --python 3.14 --from pyodide-cli==0.5.0 \
                --with pyodide-build==0.39.1 pyodide build
            ;;
    esac
}

build .
