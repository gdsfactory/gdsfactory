#!/usr/bin/env bash
# Run the benchmark (see `just bench`). ARGS go to bench.py. A local record is
# scratch (`benchmarks/<commit>.json`); the Bench workflow publishes the CI
# record to the shared S3 prefix, which is the source of truth.
set -euo pipefail

cd bench
exec uv run python bench.py "$@"
