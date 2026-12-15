#!/usr/bin/env bash
# Ensure the Emscripten that Pyodide 314.0.7 pins (5.0.3) is on PATH, plus the
# Rust toolchain Pyodide's build needs. Source it from a shell or a justfile
# line:
#
#     source scripts/pyodide-emsdk.sh
#
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./emsdk.sh
source "$here/emsdk.sh"

# `pyodide build` wants emcc and the emsdk environment.
# shellcheck disable=SC1091
source "$EMSDK/emsdk_env.sh" >/dev/null 2>&1

# maturin's Pyodide target also needs Rust 1.97.0 with rust-src and the
# emscripten std (see the `python-wasm` recipe).
if command -v rustup >/dev/null 2>&1; then
    if ! rustup toolchain list 2>/dev/null | grep -q '^1\.97\.0'; then
        echo "Installing Rust 1.97.0 (needs network)…" >&2
        rustup toolchain install 1.97.0 --profile minimal --component rust-src >&2
    fi
    rustup target add wasm32-unknown-emscripten --toolchain 1.97.0 >&2
fi

# Git Bash does not resolve the extensionless `emcc` name to `emcc.bat`.
# Use the SDK's explicit launcher and do not hide a failed probe in `echo`.
emcc="$EMSDK/upstream/emscripten/emcc"
case "${OSTYPE:-}" in
    msys*|cygwin*|win32*) emcc="$emcc.bat" ;;
esac
emcc_version="$("$emcc" --version)"
echo "Using ${emcc_version%%$'\n'*}" >&2
