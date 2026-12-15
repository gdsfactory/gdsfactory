#!/usr/bin/env python3
"""Benchmark the SDK's component library against its own history.

Run in this repository's `bench` environment (`just bench`):

    just bench [--only mmi straight] [--repeats 5] [--no-ram]
    just bench-compare benchmarks/A.json benchmarks/B.json

The workload is every cell in the SDK's `gdsfactory.components`. First each
selected cell is built once with its default arguments; a cell that raises
(a required argument, say) is recorded as `error` with the reason and left
out of the timings. Then, for the cells that build:

- import:  `import gdsfactory as gf`, open a store and import the library,
           into an empty and into a warm store.
- cells:   each cell's cold build (into a copy of a store holding only the
           import's declarations) and a hit (the same call again).
- library: every cell, in one `gdsfactory.build()` into an empty store.
- rerun:   a new process imports the library and calls every cell, over a
           store an earlier process filled.
- compose: a new top-level cell placing `--compose` references (default
           1,000) to the cached cells, each child call a hit (`bench_compose.py`).
- compose rerun: a new process imports the library and builds a new such
           cell over a store an earlier process filled with the children
           (the top-level cell is never in it).

`import`, `library` and `rerun` run one subprocess per sample and time inside
it (interpreter start-up excluded). The stores live on disk (under
`target/bench/`, the headline) and in RAM (`/dev/shm`). Each number is the
median of `--repeats` samples after a warm-up. The record goes to
`benchmarks/<commit>[-dirty].json`, a scratch file: CI is what uploads records
to S3, where they are the source of truth and the history, and a developer's
record stays scratch.

"""

from __future__ import annotations

import argparse
import datetime
import itertools
import json
import os
import pathlib
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import (
    TYPE_CHECKING,
    Literal,
    NotRequired,
    Self,
    TypedDict,
    Unpack,
    overload,
)

if TYPE_CHECKING:
    from gdsfactory._gdsf import Component


class _WorkerArgs(TypedDict, total=False):
    names: list[str]
    only: list[str] | None
    work: str
    store: str
    count: int
    variant: int
    repeats: int
    hits: int


_Build = dict[str, dict[str, str]]
_Timings = dict[str, list[float]]
_Sample = dict[str, float]
_Scenarios = TypedDict(
    "_Scenarios",
    {
        "import": _Timings,
        "cells": dict[str, dict[str, _Timings]],
        "library": _Timings,
        "rerun": dict[str, list[_Sample]],
        "compose": NotRequired[dict[str, int | list[float]]],
        "compose_rerun": NotRequired[dict[str, int | list[_Sample]]],
    },
)


class BenchmarkRecord(TypedDict):
    revision: str
    dirty: bool
    date: str
    python: str
    machine: str
    ci: bool
    gdsf_version: str
    stale_extension: str | None
    repeats: int
    hits: int
    storages: dict[str, dict[str, str]]
    build: _Build
    scenarios: _Scenarios


def _series[T](value: list[T] | int) -> list[T]:
    # Compose entries mix reference/child counts with per-store timing lists.
    if isinstance(value, int):
        raise TypeError("expected timing samples, not a count")
    return value


from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Scratch stores go under `target/` (disposable); records go to `benchmarks/`
# (checked in).
OUT = os.path.join(ROOT, "target", "bench")
RECORDS = os.path.join(ROOT, "benchmarks")
RAM = "/dev/shm"


class _FrozenDatetime(datetime.datetime):
    """A fixed clock for every worker, so a cell whose geometry takes the time
    (`version_stamp`) is the same call in every process and a re-run over a
    filled store is a hit."""

    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> Self:
        return cls(2020, 1, 1, 12, 0, 0, tzinfo=tz)

    @classmethod
    def utcnow(cls) -> Self:
        return cls(2020, 1, 1, 12, 0, 0)

    @classmethod
    def today(cls) -> Self:
        return cls(2020, 1, 1, 12, 0, 0)


def frozen_clock() -> AbstractContextManager[type[_FrozenDatetime]]:
    """The fixed clock, as a context manager (`version_stamp`).

    Importing pandas first is deliberate: replacing `datetime.datetime` with a
    subclass before a C extension first imports it crashes CPython's
    collector, so no C extension may import lazily under the patch. pandas is
    the one that does (`taper_from_csv` pulls it in), and its `nattype`
    `tp_traverse` then loops until the stack overflows. The SDK does not
    import pandas eagerly, so this does not move work into or out of a timed
    section."""
    import pandas  # noqa: F401  (see the docstring)

    return mock.patch("datetime.datetime", _FrozenDatetime)


# ---------------------------------------------------------------------------
# The library


def gdsf_cells() -> dict[str, Callable[[], Component]]:
    """Every cell in the SDK's component library, by its registered name.

    `gdsfactory.components` re-exports lazily; `dir` still
    names every export, and `getattr` imports the category that declares one,
    so this both lists the library and loads it.
    """
    import gdsfactory as gf

    cells = {}
    for name in dir(gf.components):
        if name.startswith("_"):
            continue
        value = getattr(gf.components, name)
        # A cell's wrapper carries its qualified name; a category module and a
        # cross-section factory do not.
        if hasattr(value, "cell_name"):
            cells[value.cell_name] = value
    return dict(sorted(cells.items()))


def selected(names: Iterable[str], only: Sequence[str] | None) -> list[str]:
    return [name for name in names if not only or any(part in name for part in only)]


# ---------------------------------------------------------------------------
# The build pass


def build_check(only: Sequence[str] | None, work: str) -> _Build:
    """Per selected cell: whether it builds with its default arguments, and
    why not. Only cells that build are timed."""
    import gdsfactory as gf

    gf.open_store(os.path.join(work, "build.gdsf"))
    cells = gdsf_cells()
    result = {}
    for name in selected(cells, only):
        try:
            with frozen_clock():
                cells[name]()
        except Exception as error:  # report every cell, not just the first failure
            result[name] = {
                "status": "error",
                "reason": f"{type(error).__name__}: {error}",
            }
        else:
            result[name] = {"status": "ok"}
    return result


def build_from(path: str | pathlib.Path, only: Sequence[str] | None) -> _Build:
    """A prior record's cells as a build map, for the gate's fast mode: the
    cells that record timed, so the two records time the same workload. A
    cell the library no longer has is left out."""
    with open(path) as handle:
        prior = json.load(handle)
    current = set(gdsf_cells())
    timed = prior.get("scenarios", {}).get("cells", {})
    return {
        name: {"status": "ok"}
        for name in selected(sorted(timed), only)
        if name in current
    }


# ---------------------------------------------------------------------------
# Workers: each runs in its own process and prints one JSON line.


def worker(
    scenario: str, args: _WorkerArgs
) -> _Sample | _Timings | dict[str, _Timings]:
    with frozen_clock():
        names = args["names"]
        if scenario == "import":
            return _import_sample(args)
        if scenario == "cells":
            return _cells(names, args["repeats"], args["hits"], args["work"])
        if scenario == "library":
            return _library_sample(names, args["store"])
        if scenario == "fill":
            import gdsfactory as gf

            gf.open_store(args["store"])
            cells = gdsf_cells()
            with gf.build():
                for name in names:
                    cells[name]()
            return {}
        if scenario == "rerun":
            return _rerun_sample(names, args["store"])
        if scenario == "compose":
            return _compose(names, args["count"], args["repeats"], args["store"])
        if scenario == "compose_rerun":
            return _compose_rerun_sample(
                names, args["count"], args["variant"], args["store"]
            )
        raise SystemExit(f"unknown worker scenario {scenario!r}")


def _import_sample(args: _WorkerArgs) -> _Sample:
    start = time.perf_counter()
    import gdsfactory as gf

    gf.open_store(args["store"])
    gdsf_cells()
    return {"ms": (time.perf_counter() - start) * 1000.0}


def _cells(
    names: Sequence[str], repeats: int, hits: int, work: str
) -> dict[str, _Timings]:
    """Per cell: the cold build and hit samples, in ms."""
    import gdsfactory as gf

    result = {}
    template = os.path.join(work, "template.gdsf")
    idle = os.path.join(work, "idle.gdsf")
    gf.open_store(template)
    # Importing the library declares its factories (and builds what it
    # calls at import time) in the open store: a fresh project's state.
    cells = gdsf_cells()
    for index, name in enumerate(names):
        cold, hit = [], []
        # The first run is the warm-up and is not kept.
        for repeat in range(repeats + 1):
            store = os.path.join(work, f"run-{index}-{repeat}.gdsf")
            # Release the template before copying it, so the copy is complete.
            gf.open_store(idle)
            shutil.copytree(template, store)
            gf.open_store(store)
            start = time.perf_counter()
            cells[name]()
            elapsed = time.perf_counter() - start
            hits_ms = []
            for _ in range(hits):
                start = time.perf_counter()
                cells[name]()
                hits_ms.append((time.perf_counter() - start) * 1000.0)
            gf.open_store(idle)
            shutil.rmtree(store, ignore_errors=True)
            if repeat:
                cold.append(elapsed * 1000.0)
                hit.extend(hits_ms)
        result[name] = {"cold": cold, "hit": hit}
    return result


def _library_sample(names: Sequence[str], store: str) -> _Sample:
    import gdsfactory as gf

    gf.open_store(store)
    cells = gdsf_cells()
    start = time.perf_counter()
    with gf.build():
        for name in names:
            cells[name]()
    return {"ms": (time.perf_counter() - start) * 1000.0}


def _rerun_sample(names: Sequence[str], store: str) -> _Sample:
    start = time.perf_counter()
    import gdsfactory as gf

    gf.open_store(store)
    cells = gdsf_cells()
    calls = [cells[name] for name in names]
    imported = time.perf_counter()
    for call in calls:
        call()
    done = time.perf_counter()
    return {
        "ms": (done - start) * 1000.0,
        "import_ms": (imported - start) * 1000.0,
        "calls_ms": (done - imported) * 1000.0,
    }


def _compose(names: Sequence[str], count: int, repeats: int, store: str) -> _Timings:
    """Samples of building a new top-level cell over cached children: the
    children and one `chip` are built first (a warm-up), then each sample is
    a `chip` of a new `variant`."""
    import bench_compose
    import gdsfactory as gf

    children = ",".join(names)
    samples = []
    gf.open_store(store)
    cells = gdsf_cells()
    with gf.build():
        for name in names:
            cells[name]()
    chip = bench_compose.chip
    chip(children=children, count=count, variant=0)
    for variant in range(1, repeats + 1):
        start = time.perf_counter()
        chip(children=children, count=count, variant=variant)
        samples.append((time.perf_counter() - start) * 1000.0)
    return {"ms": samples}


def _compose_rerun_sample(
    names: Sequence[str], count: int, variant: int, store: str
) -> _Sample:
    """A new process building a new `chip` (`variant` is one no earlier
    process used) over a store holding its children. Fails if the `chip`
    itself was served from the store."""
    start = time.perf_counter()
    import gdsfactory as gf

    gf.open_store(store)
    gdsf_cells()
    import bench_compose

    chip = bench_compose.chip
    before = gf.revision()
    imported = time.perf_counter()
    chip(children=",".join(names), count=count, variant=variant)
    done = time.perf_counter()
    if gf.revision() == before:
        raise SystemExit(
            f"compose rerun: chip(variant={variant}) was served from the store, not built"
        )
    return {
        "ms": (done - start) * 1000.0,
        "import_ms": (imported - start) * 1000.0,
        "calls_ms": (done - imported) * 1000.0,
    }


@overload
def run_worker(scenario: Literal["build"], **args: Unpack[_WorkerArgs]) -> _Build: ...
@overload
def run_worker(
    scenario: Literal["cells"], **args: Unpack[_WorkerArgs]
) -> dict[str, _Timings]: ...
@overload
def run_worker(
    scenario: Literal["compose"], **args: Unpack[_WorkerArgs]
) -> _Timings: ...
@overload
def run_worker(
    scenario: Literal["import", "fill", "library", "rerun", "compose_rerun"],
    **args: Unpack[_WorkerArgs],
) -> _Sample: ...
def run_worker(
    scenario: str, **args: Unpack[_WorkerArgs]
) -> _Build | _Sample | _Timings | dict[str, _Timings]:
    """Runs a worker in a fresh interpreter and returns its JSON."""
    completed = subprocess.run(
        [
            sys.executable,
            os.path.abspath(__file__),
            "_worker",
            scenario,
            json.dumps(args),
        ],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,
    )
    if completed.returncode != 0:
        raise SystemExit(f"worker {scenario} failed:\n{completed.stderr[-4000:]}")
    return json.loads(completed.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------------------
# The benchmark


def benchmark(args: argparse.Namespace) -> None:
    os.makedirs(OUT, exist_ok=True)
    storages = {"disk": OUT}
    if not args.no_ram and os.path.isdir(RAM):
        storages["ram"] = RAM
    works = {
        kind: tempfile.mkdtemp(prefix="bench-", dir=base)
        for kind, base in storages.items()
    }
    try:
        return _benchmark(args, works)
    finally:
        for work in works.values():
            shutil.rmtree(work, ignore_errors=True)


def _benchmark(args: argparse.Namespace, works: Mapping[str, str]) -> None:
    stale = _stale_extension()
    if stale:
        print(
            f"warning: the gdsfactory10 extension is older than {stale}; run `just venv` to rebuild it",
            flush=True,
        )

    if args.cells_from:
        # The fast gate path: time the cells a prior record timed, without the
        # build pass, so the pull request's record and the baseline time the
        # same workload.
        built = build_from(args.cells_from, args.only)
        print(f"build: {len(built)} cells reused from {args.cells_from}", flush=True)
    else:
        print("build: each cell with its default arguments", flush=True)
        built = run_worker("build", names=[], only=args.only, work=works["disk"])
    ok = [name for name, entry in built.items() if entry["status"] == "ok"]
    _print_build(built)
    if not ok:
        raise SystemExit("no cell builds; nothing to time")

    repeats = args.repeats
    scenarios: _Scenarios = {"import": {}, "cells": {}, "library": {}, "rerun": {}}

    def samples(label: str, run: Callable[[], _Sample]) -> list[_Sample]:
        run()  # warm-up, not kept
        values = [run() for _ in range(repeats)]
        print(f"  {label:<28} {_summary([v['ms'] for v in values])}", flush=True)
        return values

    print("import", flush=True)
    for kind, work in works.items():
        scenarios["import"][f"gdsf/{kind}/empty"] = [
            v["ms"]
            for v in samples(
                f"gdsfactory10 {kind}, empty store",
                lambda work=work: run_worker(
                    "import", names=[], store=tempfile.mkdtemp(dir=work)
                ),
            )
        ]
        warm = os.path.join(work, "warm.gdsf")
        run_worker("import", names=[], store=warm)
        scenarios["import"][f"gdsf/{kind}/warm"] = [
            v["ms"]
            for v in samples(
                f"gdsfactory10 {kind}, warm store",
                lambda warm=warm: run_worker("import", names=[], store=warm),
            )
        ]

    print("cells (cold and hit, per cell)", flush=True)
    for kind, work in works.items():
        cell_work = tempfile.mkdtemp(dir=work)
        for name, values in run_worker(
            "cells", names=ok, repeats=repeats, hits=args.hits, work=cell_work
        ).items():
            scenarios["cells"].setdefault(name, {})[f"gdsf/{kind}"] = values
        print(f"  gdsfactory10 {kind}: done", flush=True)

    print(f"library ({len(ok)} cells)", flush=True)
    for kind, work in works.items():
        scenarios["library"][f"gdsf/{kind}"] = [
            v["ms"]
            for v in samples(
                f"gdsfactory10 {kind}",
                lambda work=work: run_worker(
                    "library", names=ok, store=tempfile.mkdtemp(dir=work)
                ),
            )
        ]

    print(f"rerun (a new process, {len(ok)} cells)", flush=True)
    for kind, work in works.items():
        filled = os.path.join(work, "filled.gdsf")
        run_worker("fill", names=ok, store=filled)
        scenarios["rerun"][f"gdsf/{kind}"] = samples(
            f"gdsfactory10 {kind}",
            lambda filled=filled: run_worker("rerun", names=ok, store=filled),
        )

    count = args.compose
    print(
        f"compose (a new top-level cell, {count} references to {len(ok)} cached cells)",
        flush=True,
    )
    scenarios["compose"] = {"references": count, "children": len(ok)}
    for kind, work in works.items():
        values = run_worker(
            "compose",
            names=ok,
            count=count,
            repeats=repeats,
            store=tempfile.mkdtemp(dir=work),
        )["ms"]
        scenarios["compose"][f"gdsf/{kind}"] = values
        print(f"  {'gdsfactory10 ' + kind:<28} {_summary(values)}", flush=True)

    # A new process per sample, each building a chip no earlier sample built,
    # over the rerun's filled store (the children, never a chip).
    print(
        f"compose rerun (a new process, a new top-level cell, {count} references)",
        flush=True,
    )
    scenarios["compose_rerun"] = {"references": count, "children": len(ok)}
    variants = itertools.count(1)
    for kind, work in works.items():
        filled = os.path.join(work, "filled.gdsf")
        scenarios["compose_rerun"][f"gdsf/{kind}"] = samples(
            f"gdsfactory10 {kind}",
            lambda filled=filled: run_worker(
                "compose_rerun",
                names=ok,
                count=count,
                variant=next(variants),
                store=filled,
            ),
        )

    record: BenchmarkRecord = {
        "revision": _git("rev-parse", "--short", "HEAD"),
        "dirty": _dirty(),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "machine": _machine(),
        "ci": _in_ci(),
        "gdsf_version": _gdsf_version(),
        "stale_extension": stale,
        "repeats": repeats,
        "hits": args.hits,
        # Where the scratch stores lived (they are gone by now), relative to
        # the repository when inside it.
        "storages": {
            kind: {
                "path": _shown(os.path.dirname(work)),
                "filesystem": _filesystem(work),
            }
            for kind, work in works.items()
        },
        "build": built,
        "scenarios": scenarios,
    }
    _print_report(record)
    name = record["revision"] + ("-dirty" if record["dirty"] else "")
    path = args.json or os.path.join(RECORDS, f"{name}.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as handle:
        handle.write(_dumps(record))
    print(f"\nwrote {_shown(path)}")


# ---------------------------------------------------------------------------
# Reporting


def _dumps(record: BenchmarkRecord) -> str:
    """The record as JSON for checking in: samples rounded to 1 us, and each
    list of numbers on one line, so a record stays small and readable."""

    def rounded(value: object) -> object:
        if isinstance(value, float):
            return round(value, 3)
        if isinstance(value, dict):
            return {key: rounded(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rounded(item) for item in value]
        return value

    text = json.dumps(rounded(record), indent=1)
    # A list of plain numbers, spread one per line by `indent`, back on one.
    number = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"
    pattern = re.compile(r"\[\s*(" + number + r"(?:,\s*" + number + r")*)\s*\]")
    return (
        pattern.sub(
            lambda match: (
                "[" + ", ".join(re.split(r",\s*", match.group(1).strip())) + "]"
            ),
            text,
        )
        + "\n"
    )


def _median(values: Sequence[float]) -> float:
    return statistics.median(values) if values else float("nan")


def _quartiles(values: Sequence[float]) -> tuple[float, float]:
    if len(values) < 2:
        return values[0], values[0]
    q = statistics.quantiles(values, n=4)
    return q[0], q[2]


def _summary(values: Sequence[float]) -> str:
    low, high = _quartiles(values)
    return f"{_median(values):9.2f} ms  [{low:.2f}-{high:.2f}]"


def _print_build(built: _Build) -> None:
    counts = {}
    for entry in built.values():
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    print(
        "  "
        + ", ".join(f"{count} {status}" for status, count in sorted(counts.items()))
    )
    for name, entry in built.items():
        if entry["status"] != "ok":
            print(f"  {entry['status']:<6} {name}: {entry.get('reason', '')}")


def _print_report(record: BenchmarkRecord) -> None:
    scenarios = record["scenarios"]
    kinds = list(record["storages"])
    print("\n# Summary (median ms)\n")
    print(
        f"{'scenario':<28}" + "".join(f"{f'gdsfactory10 {kind}':>14}" for kind in kinds)
    )

    def row(label: str, values: Mapping[str, float]) -> None:
        print(f"{label:<28}" + "".join(f"{values[kind]:14.2f}" for kind in kinds))

    row(
        "import, empty store",
        {k: _median(scenarios["import"][f"gdsf/{k}/empty"]) for k in kinds},
    )
    row(
        "import, warm store",
        {k: _median(scenarios["import"][f"gdsf/{k}/warm"]) for k in kinds},
    )
    cells = scenarios["cells"]
    for measure in ("cold", "hit"):
        row(
            f"cells, sum of {measure}",
            {
                k: sum(
                    _median(c[f"gdsf/{k}"][measure])
                    for c in cells.values()
                    if f"gdsf/{k}" in c
                )
                for k in kinds
            },
        )
    row("library", {k: _median(scenarios["library"][f"gdsf/{k}"]) for k in kinds})
    for part, label in (
        ("ms", "rerun"),
        ("import_ms", "  of which import"),
        ("calls_ms", "  of which calls"),
    ):
        row(
            label,
            {
                k: _median([s[part] for s in scenarios["rerun"][f"gdsf/{k}"]])
                for k in kinds
            },
        )

    compose = scenarios.get("compose")
    if compose:
        row(
            f"compose, {compose['references']} refs",
            {k: _median(_series(compose[f"gdsf/{k}"])) for k in kinds},
        )

    rerun = scenarios.get("compose_rerun")
    if rerun:
        for part, label in (
            ("ms", f"compose rerun, {rerun['references']} refs"),
            ("import_ms", "  of which import"),
            ("calls_ms", "  of which the chip"),
        ):
            row(
                label,
                {
                    k: _median([s[part] for s in _series(rerun[f"gdsf/{k}"])])
                    for k in kinds
                },
            )

    print(
        f"\n# Cells (median ms, slowest cold build first; {kinds[0]} is the headline)\n"
    )
    print(
        f"{'cell':<44}" + "".join(f"{f'{k} cold':>11}{f'{k} hit':>10}" for k in kinds)
    )
    order = sorted(
        cells,
        key=lambda name: (
            -_median(cells[name].get(f"gdsf/{kinds[0]}", {}).get("cold", [0]))
        ),
    )
    for name in order:
        entry = cells[name]
        line = f"{name.removeprefix('gdsfactory.components.'):<44}"
        for k in kinds:
            ours = entry.get(f"gdsf/{k}", {})
            line += f"{_median(ours.get('cold', [])):11.2f}{_median(ours.get('hit', [])):10.2f}"
        print(line)
    storages = ", ".join(
        f"{kind} on {info['filesystem']}" for kind, info in record["storages"].items()
    )
    print(
        f"\n{record['repeats']} samples each after a warm-up, {record['hits']} hits per cold run; stores: {storages}."
    )


def comparison_labels(*name_sets: Collection[str]) -> dict[str, str]:
    """Match moved cells by unique short name, retaining ambiguous full names.

    Uniqueness is checked within each record: two factories called `straight`
    in one library must not be collapsed or silently paired across records.
    """
    ambiguous = set()
    for names in name_sets:
        seen = set()
        for name in names:
            short = name.rsplit(".", 1)[-1]
            if short in seen:
                ambiguous.add(short)
            seen.add(short)
    return {
        name: name.removeprefix("gdsfactory.components.")
        if name.rsplit(".", 1)[-1] in ambiguous
        else name.rsplit(".", 1)[-1]
        for names in name_sets
        for name in names
    }


def compare(a_path: str | pathlib.Path, b_path: str | pathlib.Path) -> None:
    """Two records side by side, as markdown: the summary, then each cell."""
    with open(a_path) as handle:
        a = json.load(handle)
    with open(b_path) as handle:
        b = json.load(handle)

    def ident(record: BenchmarkRecord) -> str:
        return record["revision"] + ("-dirty" if record["dirty"] else "")

    labels = comparison_labels(a["scenarios"]["cells"], b["scenarios"]["cells"])

    def ours[T](entries: Mapping[str, T]) -> dict[str, T]:
        # Only the SDK's own timings: an older record's gdsfactory9 entries are
        # ignored.
        return {key: value for key, value in entries.items() if key.startswith("gdsf/")}

    def summary(record: BenchmarkRecord) -> dict[str, float]:
        s = record["scenarios"]
        out = {}
        for key, values in ours(s["import"]).items():
            out[f"import {key}"] = _median(values)
        for key, values in ours(s["library"]).items():
            out[f"library {key}"] = _median(values)
        for key, samples in ours(s["rerun"]).items():
            out[f"rerun {key}"] = _median([sample["ms"] for sample in samples])
        for key, samples in ours(s.get("compose", {})).items():
            out[f"compose {key}"] = _median(_series(samples))
        for key, samples in ours(s.get("compose_rerun", {})).items():
            out[f"compose rerun {key}"] = _median(
                [sample["ms"] for sample in _series(samples)]
            )
        for name, entry in s["cells"].items():
            for key, values in ours(entry).items():
                out[f"{labels[name]} cold {key}"] = _median(values["cold"])
        return out

    left, right = summary(a), summary(b)
    print(
        f"`{ident(a)}` ({a['date']}) against `{ident(b)}` ({b['date']}); median ms, change = new / old.\n"
    )
    timed = [
        {labels[name] for name in record["scenarios"]["cells"]} for record in (a, b)
    ]
    if timed[0] != timed[1]:
        print(
            f"**The records time different cells ({len(timed[0])} and {len(timed[1])}):** the library, rerun and compose"
            " rows are not comparable; the per-cell rows are.\n"
        )
    print(f"| measure | {ident(a)} | {ident(b)} | change |")
    print("| --- | ---: | ---: | ---: |")
    for key in [k for k in left if k in right]:
        old, new = left[key], right[key]
        change = f"{new / old:.2f}x" if old else ""
        print(f"| {key} | {old:.2f} | {new:.2f} | {change} |")


# ---------------------------------------------------------------------------
# Environment


def _shown(path: str | pathlib.Path) -> str:
    """`path` relative to the repository when inside it, else as given."""
    path = os.path.abspath(path)
    return os.path.relpath(path, ROOT) if path.startswith(ROOT + os.sep) else path


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _dirty() -> bool:
    """Whether the tree has changes a record must not carry.

    A `uv.lock` (the root one, or one under a subdirectory) is a resolution
    artifact that `uv` may bump on its own; it is not part of the library
    being measured, so it does not make a record `-dirty`.
    """
    try:
        # Read the status raw: `_git` strips the output, which would eat the
        # leading status column of the first line.
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return True
    return any(
        (path := line[3:].strip()) and not path.endswith("uv.lock")
        for line in status.splitlines()
    )


def _in_ci() -> bool:
    """Whether the run is a GitHub Actions job."""
    return os.environ.get("GITHUB_ACTIONS") == "true"


def _machine() -> str:
    """The machine a record came from, for like-with-like comparison.

    A GitHub Actions runner is labelled apart from a developer's machine:
    both report ``Linux x86_64``, but their timings are not comparable and a
    runner's record is not checked in (the Pages workflow keeps it in the
    ``bench-history`` artifact instead).
    """
    machine = f"{platform.system()} {platform.machine()}"
    return f"GitHub Actions ({machine})" if _in_ci() else machine


def _filesystem(path: str | pathlib.Path) -> str:
    """The filesystem type `path` is on, so a reader can tell a RAM disk."""
    # GNU df names ext4 as such (`stat -f` says ext2/ext3); macOS has neither
    # flag, so fall back to `mount`'s line for the path's device.
    try:
        return subprocess.run(
            ["df", "--output=fstype", path], capture_output=True, text=True, check=True
        ).stdout.split()[-1]
    except (OSError, subprocess.CalledProcessError, IndexError):
        pass
    try:
        device = (
            subprocess.run(["df", path], capture_output=True, text=True, check=True)
            .stdout.splitlines()[-1]
            .split()[0]
        )
        for line in subprocess.run(
            ["mount"], capture_output=True, text=True, check=True
        ).stdout.splitlines():
            if line.startswith(device + " "):
                return line.split("(")[-1].split(",")[0]
    except (OSError, subprocess.CalledProcessError, IndexError):
        pass
    return "unknown"


def _gdsf_version() -> str:
    """The SDK's version (`gdsfactory.__version__`), in the build environment."""
    import gdsfactory

    return gdsfactory.__version__


def _stale_extension() -> str | None:
    """A Rust source newer than the built extension, if any."""
    import gdsfactory._gdsf as extension

    built = os.path.getmtime(extension.__file__)
    # The Python binding is the root crate, not crates/gdsf-python.
    sources = [os.path.join(ROOT, "src")]
    sources.extend(
        os.path.join(ROOT, "crates", crate, "src")
        for crate in ("gdsf-sdk", "gdsf-db", "gdsf-types")
    )
    for source in sources:
        for directory, _, files in os.walk(source):
            for file in files:
                path = os.path.join(directory, file)
                if file.endswith(".rs") and os.path.getmtime(path) > built:
                    return os.path.relpath(path, ROOT)
    return None


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        scenario, args = sys.argv[2], json.loads(sys.argv[3])
        if scenario == "build":
            result = build_check(args["only"], args["work"])
        else:
            result = worker(scenario, args)
        print(json.dumps(result))
        return
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        parser = argparse.ArgumentParser(
            prog="bench.py compare", description="Compare two benchmark records."
        )
        parser.add_argument("old")
        parser.add_argument("new")
        args = parser.parse_args(sys.argv[2:])
        compare(args.old, args.new)
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--repeats", type=int, default=5, help="samples per measurement (default 5)"
    )
    parser.add_argument(
        "--hits",
        type=int,
        default=5,
        help="hits timed after each cold build (default 5)",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=[],
        help="only cells whose name contains one of these",
    )
    parser.add_argument(
        "--compose",
        type=int,
        default=1000,
        help="references in the compose scenario's top-level cell (default 1000)",
    )
    parser.add_argument(
        "--no-ram", action="store_true", help="skip the stores-in-RAM runs"
    )
    parser.add_argument(
        "--json", help="where to write the record (default benchmarks/<commit>.json)"
    )
    parser.add_argument(
        "--cells-from",
        help="time the cells this record timed, without the build pass (the gate's fast mode)",
    )
    benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
