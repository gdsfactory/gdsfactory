#!/usr/bin/env python3
"""Generate the migration guide's derived regions from the mirror ledger.

`mirror.toml` (`just ledger-mirror`) is
the source of truth for every mirrored name's disposition. This turns it into
the guide's per-name pages: the counts and full name index on the overview,
and the grouped removed / removed-with-alternative / partial tables. The
authored prose lives in the Markdown files; only the regions between the
`<!-- gen:…:start -->` / `<!-- gen:…:end -->` markers are written here, so the
guide cannot drift from the ledger.

Run `just docs-gen`. Nothing is written when nothing changed.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "mirror.toml"
DOCS = ROOT / "docs/migration"
REPO = "https://github.com/gdsfactory/gdsfactory/blob/main"

GEN_BANNER = (
    "*Generated from [`mirror.toml`](%s/mirror.toml) by "
    "`just docs-gen`; do not edit by hand.*" % REPO
)

# The ledger's statuses, in the order the overview presents them.
STATUSES = [
    ("Fully ported", "fully-ported"),
    ("Semi-ported", "semi-ported"),
    ("Pending", "pending"),
    ("Review", "review"),
    ("Removed with an alternative", "removed-with-alternative"),
    ("Removed", "removed"),
]
STATUS_LABELS = {slug: label for label, slug in STATUSES}


def format_entry_note(entry: dict[str, object]) -> str:
    """Human-readable one-line note for a ledger entry."""
    if entry.get("status") == "semi-ported":
        parts = []
        alternative = entry.get("alternative") or {}
        if alternative:
            parts.append(
                "alternative: " + ", ".join(f"{k}->{v}" for k, v in alternative.items())
            )
        pending = entry.get("pending") or []
        if pending:
            parts.append("pending: " + ", ".join(pending))
        removed = entry.get("removed") or {}
        if removed:
            parts.append(
                "removed: "
                + ", ".join(f"{k} ({reason})" for k, reason in removed.items())
            )
        review = entry.get("review") or []
        if review:
            parts.append("review: " + ", ".join(review))
        return "; ".join(parts)
    return str(entry.get("note", ""))


def load_ledger(text: str) -> list[tuple[str, dict[str, object]]]:
    """`(name, entry)` for every entry in `mirror.toml`, sorted by name."""
    data = tomllib.loads(text)
    names = data.get("names", {})
    return sorted(names.items(), key=lambda item: item[0])


def fold(names: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    """Collapse a re-export and its module sibling (one is a dotted prefix).

    Returns the kept names and, for each, the aliases folded into it.
    """
    kept: list[str] = []
    aliases: dict[str, list[str]] = {}
    for name in sorted(set(names), key=lambda n: (len(n), n)):
        parent = next((k for k in kept if name == k or name.startswith(k + ".")), None)
        if parent is None:
            kept.append(name)
            aliases[name] = []
        else:
            aliases[parent].append(name)
    return kept, aliases


def group(entries: list[tuple[str, dict[str, object]]]) -> list[tuple[str, list]]:
    """Group entries by note (the reason), largest group first."""
    groups: dict[str, list] = {}
    for name, entry in entries:
        note = format_entry_note(entry)
        groups.setdefault(note, []).append((name, str(entry.get("kind", "-"))))
    ordered = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    return [(note, members) for note, members in ordered]


def split_alternative(note: str) -> tuple[str, str | None]:
    """Split a removed note into its reason and its `use … instead` alternative."""
    match = re.search(r"\s*;?\s*use (.+?) instead", note)
    if match:
        return note[: match.start()].rstrip(" ;."), match.group(1)
    return note, None


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------


def render_counts(entries: list[tuple[str, dict[str, object]]]) -> str:
    total = len(entries)
    counts = {
        label: sum(1 for _, entry in entries if entry.get("status") == slug)
        for label, slug in STATUSES
    }
    lines = [
        GEN_BANNER,
        "",
        f"**{total} names.** "
        + ", ".join(
            f"**{counts[status]} {status.lower()}**"
            if status in ("Fully ported", "Removed with an alternative", "Removed")
            else f"{counts[status]} {status.lower()}"
            for status, _ in STATUSES
        )
        + ".",
        "",
        "| status | names | |",
        "| --- | ---: | --- |",
    ]
    descriptions = {
        "Fully ported": "implemented, every gdsfactory9 argument accepted under its own name",
        "Semi-ported": "implemented, with some gdsfactory9 arguments dropped or renamed — [see the list](partial.md)",
        "Pending": "a live `@stub` gdsfactory10 means to build",
        "Review": "a live `@stub` waiting on a maintainer's decision",
        "Removed with an alternative": "not carried, a replacement named — [see the list](removed-with-alternatives.md)",
        "Removed": "not carried, no replacement — [see the list](removed.md)",
    }
    for status, _ in STATUSES:
        if counts[status] == 0:
            continue
        lines.append(f"| {status} | {counts[status]} | {descriptions[status]} |")
    return "\n".join(lines)


def render_name_index(entries: list[tuple[str, dict[str, object]]]) -> str:
    lines = [
        GEN_BANNER,
        "",
        "| name | kind | status | note |",
        "| --- | --- | --- | --- |",
    ]
    for name, entry in entries:
        kind = str(entry.get("kind", "-"))
        status_label = STATUS_LABELS[str(entry["status"])].lower()
        note = format_entry_note(entry).replace("|", "\\|")
        lines.append(f"| `{name}` | {kind} | {status_label} | {note} |")
    return "\n".join(lines)


def render_alternatives(entries: list[tuple[str, dict[str, object]]]) -> str:
    lines = [GEN_BANNER, ""]
    for note, members in group(entries):
        reason, alternative = split_alternative(note)
        lines.append(f"### {reason}")
        lines.append("")
        if alternative:
            lines.append('!!! abstract "Use instead"')
            lines.append(f"    **{alternative.capitalize()}.**")
            lines.append("")
        kept, aliases = fold([name for name, _ in members])
        kinds = dict(members)
        lines.append("| name | kind |")
        lines.append("| --- | --- |")
        for name in sorted(kept):
            suffix = "".join(f"<br><small>`{a}`</small>" for a in aliases[name])
            lines.append(f"| `{name}`{suffix} | {kinds[name]} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_removed(entries: list[tuple[str, dict[str, object]]]) -> str:
    lines = [GEN_BANNER, ""]
    for note, members in group(entries):
        reason, _ = split_alternative(note)
        lines.append(f"### {reason}")
        lines.append("")
        kept, aliases = fold([name for name, _ in members])
        kinds = dict(members)
        lines.append("| name | kind |")
        lines.append("| --- | --- |")
        for name in sorted(kept):
            suffix = "".join(f"<br><small>`{a}`</small>" for a in aliases[name])
            lines.append(f"| `{name}`{suffix} | {kinds[name]} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_partial(entries: list[tuple[str, dict[str, object]]]) -> str:
    lines = [GEN_BANNER, ""]

    gaps = []
    renames = []
    removals = []
    reviews = []
    type_divergences = []
    for name, entry in entries:
        kind = str(entry.get("kind", "-"))
        pending = entry.get("pending") or []
        alternative = entry.get("alternative") or {}
        removed = entry.get("removed") or {}
        review = entry.get("review") or []
        type_div = entry.get("type_divergence") or {}
        if pending:
            gaps.append((name, kind, pending))
        if alternative:
            renames.append((name, kind, alternative))
        if removed:
            removals.append((name, kind, removed))
        if review:
            reviews.append((name, kind, review))
        if type_div:
            type_divergences.append((name, kind, type_div))

    lines.append("### Unimplemented arguments")
    lines.append("")
    lines.append(
        "The callable exists and works; these gdsfactory9 arguments are not "
        "implemented by gdsfactory10 yet and are reported by `GdsfDivergenceWarning` "
        "when passed."
    )
    lines.append("")
    lines.append("| name | not implemented |")
    lines.append("| --- | --- |")
    for name, kind, missing in sorted(gaps, key=lambda r: r[0]):
        joined = ", ".join(f"`{m}`" for m in missing)
        lines.append(f"| `{name}` | {joined} |")
    lines.append("")
    lines.append("### Removed arguments")
    lines.append("")
    lines.append(
        "These gdsfactory9 arguments are no longer supported. The keyword filter "
        "reports them with `GdsfDivergenceWarning`. A cell may instead raise "
        "`MigrationError` when ignoring an argument would change the layout."
    )
    lines.append("")
    lines.append("| name | removed |")
    lines.append("| --- | --- |")
    for name, kind, removed in sorted(removals, key=lambda r: r[0]):
        joined = ", ".join(f"`{param}` ({reason})" for param, reason in removed.items())
        lines.append(f"| `{name}` | {joined} |")
    lines.append("")
    lines.append("### Arguments under review")
    lines.append("")
    lines.append(
        "The callable exists and works; whether gdsfactory10 should carry these "
        "gdsfactory9 arguments awaits a maintainer, so `GdsfDivergenceWarning` "
        "reports them when passed."
    )
    lines.append("")
    lines.append("| name | under review |")
    lines.append("| --- | --- |")
    for name, kind, review in sorted(reviews, key=lambda r: r[0]):
        if isinstance(review, dict):
            joined = ", ".join(
                f"`{param}` ({reason})" if reason else f"`{param}`"
                for param, reason in review.items()
            )
        else:
            joined = ", ".join(f"`{m}`" for m in review)
        lines.append(f"| `{name}` | {joined} |")
    lines.append("")
    if type_divergences:
        lines.append("### Type divergences under review")
        lines.append("")
        lines.append(
            "The callable accepts these parameters (or returns a value) with a "
            "type that diverges from gdsfactory9."
        )
        lines.append("")
        lines.append("| name | type divergence |")
        lines.append("| --- | --- |")
        for name, kind, type_div in sorted(type_divergences, key=lambda r: r[0]):
            joined = ", ".join(
                f"`{param}` ({reason})" for param, reason in type_div.items()
            )
            lines.append(f"| `{name}` | {joined} |")
        lines.append("")
    lines.append("### Renamed arguments")
    lines.append("")
    lines.append(
        "The gdsfactory9 argument is gone under its old name; pass the gdsfactory10 "
        "argument the `try …` hint names instead."
    )
    lines.append("")
    lines.append("| name | gdsfactory9 → gdsfactory10 |")
    lines.append("| --- | --- |")
    for name, kind, alternative in sorted(renames, key=lambda r: r[0]):
        joined = ", ".join(f"`{old}` → `{new}`" for old, new in alternative.items())
        lines.append(f"| `{name}` | {joined} |")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Marker filling
# ---------------------------------------------------------------------------


def fill(path: Path, key: str, body: str) -> bool:
    """Replace the ``key`` marked region of `path` with `body`."""
    text = path.read_text(encoding="utf-8")
    begin = f"<!-- gen:{key}:start -->"
    end = f"<!-- gen:{key}:end -->"
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
    if not pattern.search(text):
        raise SystemExit(f"{path}: missing marker {begin} … {end}")
    replacement = f"{begin}\n\n{body.strip()}\n\n{end}"
    updated = pattern.sub(lambda _: replacement, text)
    if updated != text:
        path.write_text(updated, encoding="utf-8")
        return True
    return False


def main() -> int:
    entries = load_ledger(LEDGER.read_text(encoding="utf-8"))
    if not entries:
        print("no ledger entries found", file=sys.stderr)
        return 1

    by_status = {label: [] for label, _ in STATUSES}
    for name, entry in entries:
        label = STATUS_LABELS[str(entry["status"])]
        by_status[label].append((name, entry))

    jobs = [
        (DOCS / "index.md", "ledger-counts", render_counts(entries)),
        (DOCS / "name-index.md", "name-index", render_name_index(entries)),
        (DOCS / "partial.md", "partial", render_partial(by_status["Semi-ported"])),
        (
            DOCS / "removed-with-alternatives.md",
            "alternatives",
            render_alternatives(by_status["Removed with an alternative"]),
        ),
        (DOCS / "removed.md", "removed", render_removed(by_status["Removed"])),
    ]

    changed = 0
    for path, key, body in jobs:
        if not path.exists():
            print(f"skipping missing {path}", file=sys.stderr)
            continue
        changed += fill(path, key, body)

    print(f"docs-gen: {len(entries)} names, {changed} page(s) updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
