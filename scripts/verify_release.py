#!/usr/bin/env python3
"""Check release versions without importing the package (Python 3.12+).

CLI: python scripts/verify_release.py [--tag v10.0.0rc2]
Success prints only the canonical Python version; failures exit 1 on stderr.
Supported releases are X.Y.Z, X.Y.ZaN, X.Y.ZbN and X.Y.ZrcN, with no
leading zeroes. Cargo prerelease labels are alpha, beta and rc respectively.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_NUMBER = r"(?:0|[1-9][0-9]*)"
_VERSION = re.compile(
    rf"(?P<release>{_NUMBER}\.{_NUMBER}\.{_NUMBER})"
    rf"(?:(?P<label>a|b|rc)(?P<number>{_NUMBER}))?"
)


def cargo_version(version: str) -> str:
    """Translate the supported canonical PEP 440 subset into SemVer."""
    match = _VERSION.fullmatch(version) if isinstance(version, str) else None
    if match is None:
        raise ValueError(
            f"Unsupported release version {version!r}; expected X.Y.Z or "
            "X.Y.Z{a,b,rc}N without leading zeroes (no dev/post/local/epoch versions)"
        )
    release = match["release"]
    if match["label"] is None:
        return release
    label = {"a": "alpha", "b": "beta", "rc": "rc"}[match["label"]]
    return f"{release}-{label}.{match['number']}"


def literal_version(path: Path) -> str:
    """Read a single top-level literal __version__ assignment, never execute it."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    values = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "__version__" for t in targets):
            values.append(node.value)
    if (
        len(values) != 1
        or not isinstance(values[0], ast.Constant)
        or not isinstance(values[0].value, str)
    ):
        raise ValueError(f"{path}: expected exactly one literal __version__ string")
    return values[0].value


def _load_toml(path: Path) -> dict:
    with path.open("rb") as stream:
        return tomllib.load(stream)


def _equal(label: str, actual: object, expected: str) -> None:
    if actual != expected:
        raise ValueError(f"{label}: expected {expected!r}, found {actual!r}")


def verify_release(tag: str | None = None, root: Path | None = None) -> str:
    """Validate all four version sources and an optional exact v-prefixed tag."""
    root = ROOT if root is None else Path(root)
    project = _load_toml(root / "pyproject.toml").get("project", {})
    version = project.get("version")
    expected = cargo_version(version)
    package = _load_toml(root / "Cargo.toml").get("package", {})
    _equal("Cargo.toml package.name", package.get("name"), "gdsf-python")
    _equal("Cargo.toml package.version", package.get("version"), expected)
    packages = _load_toml(root / "Cargo.lock").get("package", [])
    matches = [p for p in packages if p.get("name") == "gdsf-python"]
    if len(matches) != 1 or "source" in matches[0]:
        raise ValueError("Cargo.lock: expected exactly one local gdsf-python package")
    _equal("Cargo.lock gdsf-python version", matches[0].get("version"), expected)
    _equal(
        "python/gdsfactory/_version.py",
        literal_version(root / "python/gdsfactory/_version.py"),
        version,
    )
    if tag is not None:
        _equal("Release tag", tag, f"v{version}")
    return version


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="Exact release tag, including the v prefix")
    args = parser.parse_args(argv)
    try:
        version = verify_release(tag=args.tag)
    except (OSError, ValueError, SyntaxError, TypeError, AttributeError) as error:
        print(f"Release verification failed: {error}", file=sys.stderr)
        return 1
    print(version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
