#!/usr/bin/env python3
"""Write the ported gdsfactory suite's ledger, `ported/tests/LEDGER.md`.

Run in the ported suite's environment (`just test-ledger`). It runs the suite
under `ported/tests/` once, collects the result, and writes:

- a **history** row per run (date, commit, pass/fail/error/import-error/skip),
  preserved across runs between the `<!-- runs:start -->`/`<!-- runs:end -->`
  markers; and
- one row per **red** test of this run, with its status, a one-line reason and a
  **disposition**:

  - `gap` — gdsfactory10 has not built the behaviour, or has re-modeled it without a
    recorded decision. This is the default: an unclassified red is work to do;
  - `known-divergence` — gdsfactory10 has deliberately diverged, so the red is expected.
    The rule and its reason are hand-kept below, as `ledger_mirror.py` keeps its
    review notes;
  - `review` — the disposition needs a maintainer's decision.

The status is read from the run; only the disposition rules are hand-kept, so
the ledger and the run cannot disagree about what is red.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "ported", "tests", "LEDGER.md")

#: The Hypothesis seed the run is generated from. A ledger row is a snapshot, so
#: it must be reproducible: `tests/components/test_upstream_parity.py` draws a
#: random cell and random arguments each run, and without a seed the same commit
#: yields a different pass/fail count every time, which is not a ledger. Override
#: with `GDSF_LEDGER_SEED` to explore other draws.
SEED = os.environ.get("GDSF_LEDGER_SEED", "0")

# (regex on the reason, disposition, note). The first match wins; a red test
# that matches none is a `gap`. The reason is the last line of the failure or
# import-error traceback.
#
# A rule must name the record that owns the divergence, and it must describe a
# **model** divergence (a removed name, a gdsfactory-only helper), never a
# wording. A re-model belongs on the test as a `pytest.mark.skip` with its
# reason, not here: a past change
# renamed the in-memory component name, which quietly stopped the old
# `gdsfactory.components` rule from matching and flipped six rows from
# `known-divergence` to `gap` without any code changing. That rule is gone: the
# demo-owned library it described is mirrored now.
# A skip has one of three kinds. **accepted-divergence**: gdsfactory10 deliberately
# produces a different result from gdsfactory and we keep gdsfactory10's — a route's
# `length` is the standing example. **decided**: a record says gdsfactory10 will not build
# the thing at all (it removed a name, or has no KLayout to build it on).
# **open**: a capability nobody has built yet, or a question nobody has answered —
# the only kind that is work. `@pytest.mark.accepted_divergence` and
# `@pytest.mark.decided` tag a skip directly (`tests/conftest.py`); these patterns
# classify the ported suite's existing reasons, which cite the record in prose
# instead. A reason that is a *deferral* (an ADR that says "later", or an entry in
# `deferred_decisions.md`) is open unless it is named accepted here.
ACCEPTED_RULES = [
    (
        r"`Route\.length`",
        "the route length is the sum of the placed cells, not the spine "
        "(deferred_decisions.md entry 5, accepted)",
    ),
    (
        r"rounding-scale XOR sliver|snaps the extruded polygon",
        "gdsfactory10 rounds geometry independently of gdsfactory (a re-model, accepted)",
    ),
    (
        r"`Port\.width` is microns|derives `Port\.info|keys `get_polygons",
        "a re-modelled port or polygon surface (accepted)",
    ),
    (
        r"layer stack as dataclasses|the store caches|`post_process` is a cell",
        "gdsfactory10's store and model replace the kfactory layout (accepted)",
    ),
    (
        r"`route_bundle\(port1=|no layer-transition model",
        "a divergence an ADR permits, warned rather than hidden (accepted)",
    ),
]

DECIDED_RULES = [
    (
        r"klayout|`kdb|" "kdb\.|" "kcl|kfactory|Component\.locked|KLayoutTechnology",
        "gdsfactory10 has no KLayout/kfactory to build it on",
    ),
    (
        r"gdsfactory10 removed|was removed|removed with|gdsfactory10 re-models|re-models the|not part of gdsfactory10's model",
        "a name gdsfactory10 removed or a model it re-modelled",
    ),
    (
        r"gdsfactory10 names a cell <module>\.<leaf>",
        "the component-naming re-model",
    ),
    (
        r"gdsfactory10 snaps the extruded polygon|gdsfactory10 keys `get_polygons|"
        "derives `Port\.info",
        "a re-modelled port or polygon surface",
    ),
]


# A reason that is a **deferral** wins over the decided patterns below: these are
# the open entries of `deferred_decisions.md`, where no answer has been given yet
# even when the prose mentions a re-model.
OPEN_RULES = [
    r"`Route\.length`",
    r"ridge endpoint profiles",
    r"share a display name",
    r"on_placer_error",
    r"offset/over_under/fix_width/fill/trim/absorb",
    r"recursive layer ops are accepted but not honored",
]


def is_accepted(reason: str) -> bool:
    """Whether a skip is a divergence we accepted rather than a thing to build."""
    if reason.startswith("accepted-divergence: "):
        return True
    return any(re.search(pattern, reason) for pattern, _ in ACCEPTED_RULES)


def is_decided(reason: str) -> bool:
    """Whether a skip is a decision rather than a capability nobody built."""
    if reason.startswith("decided: "):
        return True
    if is_accepted(reason):
        return False
    if any(re.search(pattern, reason) for pattern in OPEN_RULES):
        return False
    return any(re.search(pattern, reason) for pattern, _ in DECIDED_RULES)


RULES = [
    (
        r"was removed",
        "known-divergence",
        "a name gdsfactory10 removed (MigrationError)",
    ),
    (
        r"No module named 'docs",
        "known-divergence",
        "a gdsfactory-only docs helper",
    ),
]

# test-id prefix -> note. A red test whose id starts with a prefix is a
# maintainer's call; empty until one is made.
REVIEW: dict[str, str] = {}

ORDER = {"review": 0, "gap": 1, "known-divergence": 2}
RANK = {"passed": 0, "skipped": 1, "xfail": 1, "failed": 2, "error": 3}


def _skip_reason(longrepr: object) -> str:
    """The reason of a skip: pytest's `(path, lineno, reason)` tuple, unwrapped.

    A skipped report's `longrepr` is a tuple (an in-body `pytest.skip`) or a
    string (a marker), and either may carry pytest's own `Skipped: ` prefix. The
    ledger splits decided from open on the reason, so it has to be the reason
    itself and nothing around it.
    """
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        reason = str(longrepr[2])
    else:
        reason = str(longrepr)
    while reason.startswith("Skipped: "):
        reason = reason[len("Skipped: ") :]
    return reason.strip()


def _last_line(longrepr: object) -> str:
    """The reason of a traceback: its assertion or error line, trimmed.

    The last line of an assertion failure is usually pytest's `where …`
    explanation, whose `… object at 0x…` is a fresh address every run — a
    committed ledger must not move because the allocator did, so the
    explanation is skipped for the assertion line and addresses are elided.
    """
    if longrepr is None:
        return ""
    lines = [line.strip() for line in str(longrepr).splitlines() if line.strip()]
    if not lines:
        return ""
    meaningful = [
        line
        for line in lines
        if re.search(r"Error|assert ", line) and not line.startswith("where ")
    ]
    reason = re.sub(r"^E\s+", "", meaningful[-1] if meaningful else lines[-1])
    reason = re.sub(r"0x[0-9a-fA-F]+", "0x…", reason)
    # The difftest run lands in a fresh temp directory per run, so name it by
    # what it is rather than by where the allocator put it.
    reason = re.sub(r"\S*gdsf-difftest\S*", "<run>.gds", reason)
    return reason.replace(ROOT + os.sep, "")[:160]


class Collector:
    """A pytest plugin: one status and reason per test, plus collection errors."""

    def __init__(self) -> None:
        self.results: dict[str, tuple[str, str]] = {}
        self.import_errors: dict[str, str] = {}

    def _record(self, nodeid: str, status: str, reason: str) -> None:
        prior = self.results.get(nodeid)
        if prior is None or RANK[status] > RANK[prior[0]]:
            self.results[nodeid] = (status, reason)

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.outcome == "skipped":
            status = "xfail" if hasattr(report, "wasxfail") else "skipped"
            self._record(report.nodeid, status, _skip_reason(report.longrepr))
        elif report.outcome == "failed":
            # A `call` failure is a `failed`; a setup/teardown failure, which
            # pytest's summary calls an `error`, is a `TestReport` with
            # `outcome == "failed"` and `when != "call"`.
            status = "failed" if report.when == "call" else "error"
            self._record(report.nodeid, status, _last_line(report.longrepr))
        elif report.when == "call":
            self._record(report.nodeid, "passed", "")

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.failed:
            self.import_errors[report.nodeid] = _last_line(report.longrepr)
        elif report.skipped:
            # A module-level `pytest.skip(allow_module_level=True)`: a skip that
            # never becomes a test report, so it has to be recorded here or the
            # ledger's total disagrees with pytest's own summary.
            self._record(report.nodeid, "skipped", _skip_reason(report.longrepr))


def disposition(test_id: str, reason: str) -> tuple[str, str]:
    """The disposition of a red test, from the hand-kept rules."""
    for prefix, note in REVIEW.items():
        if test_id.startswith(prefix):
            return "review", note
    for pattern, label, note in RULES:
        if re.search(pattern, reason):
            return label, note
    return "gap", ""


def history() -> list[str]:
    """The committed run rows, newest first, from the existing ledger."""
    if not os.path.exists(OUT):
        return []
    text = open(OUT, encoding="utf-8").read()
    match = re.search(r"<!-- runs:start -->\n(.*?)<!-- runs:end -->", text, re.S)
    if not match:
        return []
    rows = []
    for line in match.group(1).splitlines():
        line = line.strip()
        if line.startswith("|") and not line.startswith(("| Date", "| ---")):
            rows.append(line)
    return rows


def _commit() -> str:
    short = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        ).strip()
    )
    return f"{short}*" if dirty else short


def pytest_args() -> list[str]:
    """The arguments the ledger's pytest run is made with.

    Excludes `test_upstream_parity.py` (which is run separately by `just parity`
    and requires `upstream/.venv`), so the ledger is deterministic and offline
    just like `just test-ported`.
    """
    return [
        os.path.join(ROOT, "ported", "tests"),
        f"--ignore={os.path.join(ROOT, 'ported', 'tests', 'components', 'test_upstream_parity.py')}",
        "-q",
        "--continue-on-collection-errors",
        f"--hypothesis-seed={SEED}",
    ]


def main() -> int:
    collector = Collector()
    pytest.main(pytest_args(), plugins=[collector])

    counts: dict[str, int] = {}
    for status, _ in collector.results.values():
        counts[status] = counts.get(status, 0) + 1
    passed = counts.get("passed", 0)
    failed = counts.get("failed", 0)
    errors = counts.get("error", 0)
    skipped = counts.get("skipped", 0)
    xfail = counts.get("xfail", 0)

    # Every skip is either **decided** (a record says this will not be built) or
    # **open** (a capability that is not built yet). A decided skip is tagged by
    # `@pytest.mark.decided` (`tests/conftest.py`); an open one is a plain
    # `pytest.mark.skip`. Grouped by reason, because the difference is what
    # matters, not which test is red for it.
    skip_reasons = [
        reason for status, reason in collector.results.values() if status == "skipped"
    ]
    accepted = [reason for reason in skip_reasons if is_accepted(reason)]
    decided = [
        reason
        for reason in skip_reasons
        if is_decided(reason) and not is_accepted(reason)
    ]
    open_skips = [
        reason
        for reason in skip_reasons
        if not is_decided(reason) and not is_accepted(reason)
    ]

    def by_reason(reasons: list[str]) -> list[tuple[int, str]]:
        tally: dict[str, int] = {}
        for reason in reasons:
            tally[reason] = tally.get(reason, 0) + 1
        return sorted(
            ((count, reason) for reason, count in tally.items()), reverse=True
        )

    reds = [
        (nodeid, status, reason)
        for nodeid, (status, reason) in collector.results.items()
        if status in ("failed", "error")
    ]
    reds += [
        (nodeid, "import-error", reason)
        for nodeid, reason in collector.import_errors.items()
    ]
    reds.sort(key=lambda row: (ORDER[disposition(row[0], row[2])[0]], row[0]))

    by_disposition: dict[str, int] = {}
    meanings: dict[str, str] = {
        "gap": "gdsfactory10 has not built it, or re-modeled it without a recorded decision"
    }
    rows = []
    for nodeid, status, reason in reds:
        label, note = disposition(nodeid, reason)
        by_disposition[label] = by_disposition.get(label, 0) + 1
        if note:
            meanings.setdefault(label, note)
        rows.append((nodeid, status, label, reason))

    date = dt.date.today().isoformat()
    commit = _commit()
    run_row = (
        f"| {date} | `{commit}` | {passed} | {failed} | {errors} | "
        f"{len(collector.import_errors)} | "
        f"{skipped} ({len(decided)}/{len(accepted)}/{len(open_skips)}) | {xfail} |"
    )
    runs = [run_row, *history()]

    out = [
        "# The gdsfactory test ledger",
        "",
        "Generated by `just test-ledger` (`scripts/ledger_tests.py`); do not edit",
        "by hand. The status",
        "of every red test is read from the run; only the disposition rules are",
        "hand-kept. The run is drawn from a fixed Hypothesis seed, so a row is",
        "reproducible; `GDSF_LEDGER_SEED` picks another.",
        "",
        "## History",
        "",
        "<!-- runs:start -->",
        "| Date | Commit | Passed | Failed | Errors | Import errors | "
        "Skipped (decided/accepted/open) | Xfail |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
        *runs,
        "<!-- runs:end -->",
        "",
        "## Current run",
        "",
        f"Commit `{commit}`, hypothesis seed `{SEED}`. "
        f"{passed} passed, {failed} failed, {errors} errors, "
        f"{len(collector.import_errors)} import errors, {skipped} skipped "
        f"({len(decided)} decided, {len(accepted)} accepted, "
        f"{len(open_skips)} open), "
        f"{xfail} xfailed.",
        "",
        "| Disposition | Count | Meaning |",
        "| --- | --- | --- |",
        *[
            f"| {label} | {count} | {meanings.get(label, '')} |"
            for label, count in sorted(
                by_disposition.items(), key=lambda kv: ORDER[kv[0]]
            )
        ],
        "",
        "## Skips",
        "",
        "Three decorators, three kinds: `@pytest.mark.decided` (`decided: `) is a",
        "skip a record says will not be built, `@pytest.mark.accepted_divergence`",
        "(`accepted-divergence: `) one gdsfactory10 deliberately does differently, and a",
        "plain `pytest.mark.skip` is **open** — a capability or a question that is",
        "not resolved yet. Only the open ones are work. A skip whose reason carries",
        "no tag is classified by the hand-kept rules above instead.",
        "",
        "| Kind | Count |",
        "| --- | --- |",
        f"| decided | {len(decided)} |",
        f"| accepted divergence | {len(accepted)} |",
        f"| open | {len(open_skips)} |",
        "",
        "### Open skips, by reason",
        "",
        "| Count | Reason |",
        "| --- | --- |",
        *[
            f"| {count} | {reason.replace('|', '/')} |"
            for count, reason in by_reason(open_skips)
        ],
        "",
        "### Decided skips, by reason",
        "",
        "| Count | Reason |",
        "| --- | --- |",
        *[
            f"| {count} | {reason.replace('|', '/')} |"
            for count, reason in by_reason(decided)
        ],
        "",
        "### Accepted divergences, by reason",
        "",
        "| Count | Reason |",
        "| --- | --- |",
        *[
            f"| {count} | {reason.replace('|', '/')} |"
            for count, reason in by_reason(accepted)
        ],
        "",
        "## Red tests",
        "",
        "| Test | Status | Disposition | Reason |",
        "| --- | --- | --- | --- |",
        *[
            f"| `{nodeid}` | {status} | {label} | {reason.replace('|', '/')} |"
            for nodeid, status, label, reason in rows
        ],
        "",
    ]
    with open(OUT, "w", encoding="utf-8") as handle:
        handle.write("\n".join(out))

    print(
        f"ledger: {passed} passed, {failed} failed, {errors} errors, "
        f"{len(collector.import_errors)} import errors, {skipped} skipped "
        f"({len(decided)} decided, {len(accepted)} accepted, "
        f"{len(open_skips)} open), {xfail} xfailed"
    )
    for label, count in sorted(by_disposition.items(), key=lambda kv: ORDER[kv[0]]):
        print(f"  {label}: {count}")
    print(f"wrote {os.path.relpath(OUT, ROOT)}")
    # A scoreboard, not a gate: a red run still writes the
    # ledger and exits 0.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
