# `bench/` — the SDK's own benchmark

The performance evidence for the SDK, tracked over history. It times the SDK's
own `gdsfactory.components`: each cell is first built with its default
arguments (a cell that fails is recorded as a build error with its reason),
then the cells that build are timed for import, cold build, hit, the whole
library, a re-run and a large compose, with the store on disk and in RAM.

```
just bench [--only mmi straight] [--repeats 5] [--no-ram]
just bench-compare benchmarks/A.json benchmarks/B.json
```

The benchmark environment is this directory's uv project (`uv sync` here). It
does not use the gdsfactory9 oracle.

## Records

A record is written to `benchmarks/<commit>[-dirty].json`, a scratch file.
CI is what publishes records: every `main` run uploads its record to the shared
S3 prefix, where records are the source of truth. A developer's run stays
scratch. The gate's baseline and `bench-compare`'s history read that prefix.
Older records that also hold gdsfactory9 timings still compare: only the
`gdsf/...` timings are read.

## The gate's fast mode

`--cells-from <record>` skips the build pass and times the cells a prior
record timed, so a pull request's record and its baseline time the same
workload and the gate fits in CI. `bench_gate.py` compares the two records.
