"""Render `additions.toml` into the migration guide's post-gdsfactory9 page.

`just additions` writes `docs/migration/additions.md`; `just docs-gen` runs
`--check`, which fails when the page and the register disagree.
"""

from __future__ import annotations

import pathlib
import re
import sys
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
REGISTER = ROOT / "additions.toml"
PAGE = ROOT / "docs" / "migration" / "additions.md"

STATUSES = {"present", "partial", "missing"}
REQUIRED = ("title", "origin", "since", "status", "behaviour")
STATUS_LABEL = {"present": "carried", "partial": "partial", "missing": "**missing**"}


def load() -> dict[str, dict[str, object]]:
    features = tomllib.loads(REGISTER.read_text())["features"]
    for key, entry in features.items():
        missing = [name for name in REQUIRED if name not in entry]
        if missing:
            raise SystemExit(f"additions.toml: {key} is missing {missing}")
        if entry["status"] not in STATUSES:
            raise SystemExit(
                f"additions.toml: {key} status {entry['status']!r} is not one of "
                f"{sorted(STATUSES)}"
            )
        if not re.fullmatch(r"#\d+", str(entry["origin"])):
            raise SystemExit(
                f"additions.toml: {key} origin {entry['origin']!r} is not a PR or "
                "issue number like '#4981'"
            )
        if not entry["behaviour"]:
            raise SystemExit(f"additions.toml: {key} has no behaviour list")
    return features


def render(features: dict[str, dict[str, object]]) -> str:
    lines = [
        "# Post-gdsfactory9 additions",
        "",
        "*Generated from [`additions.toml`](https://github.com/gdsfactory/gdsfactory/blob/main/additions.toml) "
        "by `just additions`; do not edit by hand.*",
        "",
        "Work added **after** gdsfactory9, which the [name index](name-index.md)",
        "and the [divergences](index.md) pages cannot record: those compare the SDK",
        "with gdsfactory9, so a feature that only existed in the replaced",
        "implementation tree leaves no trace there. Each entry is either carried by",
        "the SDK or visibly not, and the behaviour bullets are the acceptance",
        "criteria for bringing a missing one back.",
        "",
        "| Feature | Since | Origin | Status |",
        "| --- | --- | --- | --- |",
    ]
    for entry in features.values():
        lines.append(
            f"| {entry['title']} | {entry['since']} | {entry['origin']} | "
            f"{STATUS_LABEL[str(entry['status'])]} |"
        )
    for key, entry in features.items():
        lines += ["", f"## {entry['title']}", ""]
        lines.append(f"- status: {STATUS_LABEL[str(entry['status'])]}")
        lines.append(f"- added in: {entry['origin']} ({entry['since']})")
        if entry.get("tests"):
            lines.append(f"- tests: `{entry['tests']}`")
        if entry.get("note"):
            lines.append(f"- note: {entry['note']}")
        lines += ["", "Expected behaviour:", ""]
        lines += [f"- {item}" for item in entry["behaviour"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    text = render(load())
    check = "--check" in sys.argv[1:]
    current = PAGE.read_text() if PAGE.exists() else ""
    if check:
        if current != text:
            raise SystemExit(
                f"docs/migration/additions.md is stale: run `just additions` "
                f"(register {REGISTER.name})"
            )
        print("additions: 1 file, in sync")
        return
    PAGE.write_text(text)
    print(f"additions: wrote {PAGE.relative_to(ROOT)}")


main()
