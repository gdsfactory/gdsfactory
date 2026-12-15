#!/usr/bin/env bash
# Rebuild the vendored CodeMirror bundle the executable docs use.
#
# `docs/javascripts/gdsf-exec.js` turns each `gdsf` code block into a
# syntax-highlighted CodeMirror editor. CodeMirror must be bundled into one
# module so every `@codemirror/*` package resolves to a single
# `@codemirror/state` and `@codemirror/view` instance — loading the packages
# separately makes CodeMirror reject every extension with "multiple instances of
# @codemirror/state". This script pins the packages, lets npm dedupe them, and
# bundles the small public surface into `docs/javascripts/vendor/codemirror.mjs`
# (committed, so the docs site needs no JavaScript build step).
#
# Needs Node/npm. Run from the repository root:
#
#     just docs-codemirror
#
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/.." && pwd)"
out="$root/docs/javascripts/vendor/codemirror.mjs"
build="$(mktemp -d)"

trap 'rm -rf "$build"' EXIT

cat >"$build/package.json" <<'JSON'
{
  "name": "gdsf-docs-codemirror",
  "private": true,
  "type": "module",
  "dependencies": {
    "codemirror": "^6.0.2",
    "@codemirror/lang-python": "^6.2.1",
    "@codemirror/theme-one-dark": "^6.1.3",
    "@codemirror/state": "^6.5.2"
  }
}
JSON

cat >"$build/entry.mjs" <<'JS'
// The public surface the docs runtime uses.
export { EditorView, basicSetup } from "codemirror";
export { python } from "@codemirror/lang-python";
export { oneDark } from "@codemirror/theme-one-dark";
export { Compartment } from "@codemirror/state";
JS

# A single `npm install` in a fresh directory is what dedupes the packages to
# one state/view; the explicit `^6.5.2` pin keeps them on one major line.
( cd "$build" && npm install --silent --no-audit --no-fund )

mkdir -p "$(dirname "$out")"
( cd "$build" && npx --yes esbuild@0.24.0 entry.mjs \
    --bundle --format=esm --minify --legal-comments=none \
    --outfile="$out" )
echo "wrote $out ($(wc -c <"$out") bytes)"
