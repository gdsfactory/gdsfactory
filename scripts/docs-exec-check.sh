#!/usr/bin/env bash
# Execute every ```gdsf block of the guide natively, in order, exactly as the
# browser runs it (see `just docs-exec-check`). Each page gets its own scratch
# store so the pages do not share build state.
set -euo pipefail

for page in docs/guide/*.md docs/notebooks/*.md docs/api/*.md; do
    [ -e "$page" ] || continue
    TMPDIR="$(mktemp -d)" uv run --project . --with matplotlib python scripts/docs-check-exec.py "$page"
done
