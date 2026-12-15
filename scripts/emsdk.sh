#!/usr/bin/env bash
# Ensure the pinned Emscripten toolchain is installed and expose its clang.
#
# Shared by the Pyodide wheel build (`pyodide-emsdk.sh`) and the wasm app build
# (`wasm-cc.sh`). Apple's clang has no WebAssembly backend, so a wasm-capable
# clang is needed; Pyodide pins Emscripten 5.0.3 and both reuse it.
#
# Source this script (do not execute it): it exports `EMSDK` and `EMSDK_CLANG`.
#
#     source scripts/emsdk.sh
#
set -euo pipefail

want="${EMSDK_VERSION:-5.0.3}"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
root="${EMSDK:-$repo_root/.emsdk}"

if [[ ! -x "$root/emsdk" ]]; then
    echo "Provisioning emsdk $want into $root (one-time, needs network)…" >&2
    rm -rf "$root"
    git clone --depth 1 https://github.com/emscripten-core/emsdk.git "$root" >&2
fi

# The emsdk wrapper falls back to `python3`, which on Windows is the Microsoft
# Store App Execution Alias: a stub that exits non-zero. Point it at a real
# `python` when `python3` does not run.
if [[ -z "${EMSDK_PYTHON:-}" ]] && ! python3 -c "" >/dev/null 2>&1; then
    if command -v python >/dev/null 2>&1; then
        export EMSDK_PYTHON="$(command -v python)"
    fi
fi

"$root/emsdk" install "$want" >&2
"$root/emsdk" activate "$want" >&2

export EMSDK="$root"
export EMSDK_CLANG="$root/upstream/bin/clang"
if [[ ! -x "$EMSDK_CLANG" ]]; then
    echo "emsdk clang not found at $EMSDK_CLANG" >&2
    return 1 2>/dev/null || exit 1
fi
