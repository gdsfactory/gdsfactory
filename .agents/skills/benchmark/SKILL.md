---
name: benchmark
description: Run the open core's own benchmark (`just bench`) on a clean tree, compare it with an earlier local record, and report the highlights. Use when asked to run or check a benchmark, or how fast the SDK is now.
---

# Run and compare the benchmark

`just bench` (`bench/bench.py`, `specs/benchmark.md`) times the SDK's own
`gdsfactory.components`, after recording which cells build with their default
arguments. It measures only gdsfactory10; progress is judged against earlier records.
Each run writes `benchmarks/<commit>.json`, a **scratch** file: records are
not committed. Do the steps in order and stop where a step says to.

## 1. Preflight: refuse on a dirty tree

```sh
git status --porcelain | grep -v 'uv\.lock$'
```

If this prints anything, **do not run the benchmark.** Say which files are
modified or untracked, and that a record must belong to a clean commit. Do not
stash, commit, revert or clean anything yourself. Untracked files count: a
change to a cell in `gdsfactory.components` moves the library being measured.

A `uv.lock` is a resolution artifact that `uv` may bump on its own; it is **not**
part of the library being measured, so ignore it. Do not revert it, and do not
stage it.

## 2. Rebuild, then run

```sh
( cd bench && uv sync --reinstall-package gdsfactory )   # rebuild the gdsfactory10 extension
git status --porcelain | grep -v 'uv\.lock$'       # must still be empty
just bench > "$SCRATCH/bench.txt" 2>&1             # keep the full output
```

`$SCRATCH` is a scratch directory outside the repository.

- Run it in the foreground with a long timeout (30 minutes). Do not run
  anything else heavy at the same time.
- If it exits non-zero, show the tail of the output and stop.
- If the output contains `warning: the gdsfactory10 extension is older than`, the
  rebuild did not take. Stop and say so.
- Never pass `--only`, `--repeats`, `--compose` or `--json` for a run you will
  compare. A record must be a full, default run.

## 3. Compare with an earlier record from the same machine

Pick the earlier record to compare against: the run on the base commit of the
change, made on the same machine and Python (`machine` and `python` in the
record). If there is none, run the benchmark on the base commit first, the
same way. Then:

```sh
just bench-compare "benchmarks/<previous>.json" "benchmarks/$(git rev-parse --short HEAD).json" > "$SCRATCH/compare.txt"
```

If a **summary** row (import, library, rerun, compose, compose rerun) is more
than 20% slower, **do not rerun for that alone**: a busy machine inflates both
sides and a rerun only adds noise. Report the change and say the machine may
have been busy.

## 4. Highlights

Lead with one sentence: did anything change since the earlier record? Then,
briefly:

- **One summary table:** scenario, gdsfactory10 (prev), gdsfactory10 (this run), change. Use
  gdsfactory10 on disk, the headline.
- **Changes:** 10% or more in summary rows, and any cell whose cold time
  changed by 25% or more. Treat smaller changes, and anything under 0.1 ms, as
  noise. Name the earlier commit.
- **Builds:** how many cells built with their defaults; name any cell that
  failed to build, with its reason, and any change since the earlier record.
- **Caveats:** a busy machine, a different machine, anything odd.

Do not change code, the benchmark or old records to improve the numbers. This
skill only measures and reports.

Afterwards, `git status --porcelain` must be empty (scratch records under
`benchmarks/` are gitignored).
