#!/usr/bin/env python3
"""Select the SDK API baseline and enforce its version boundary."""

import ast
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

# Bootstrap until the first SDK release tag exists. Update only to a released
# commit; changing this to the PR base would hide accumulated breaking changes.
BOOTSTRAP = "a396d3a3ac1d20a82ed650dbbb9a5cea0203d9d5"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def version(value: str) -> tuple[int, int, int, int, int]:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:-?(rc|a|b)\.?(\d+))?", value)
    if not match:
        raise ValueError(f"unsupported SDK version: {value}")
    major, minor, patch, stage, number = match.groups()
    return (
        int(major),
        int(minor),
        int(patch),
        {"a": 0, "b": 1, "rc": 2, None: 3}[stage],
        int(number or 0),
    )


def read_version(
    ref: str | None, file: str, section: str
) -> tuple[int, int, int, int, int]:
    data = git("show", f"{ref}:{file}") if ref else Path(file).read_text()
    if section == "runtime":
        module = ast.parse(data)
        value = next(
            (
                node.value
                for node in module.body
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "__version__"
                    for target in node.targets
                )
            ),
            None,
        )
        if value is None:
            raise ValueError("missing runtime SDK version")
        return version(ast.literal_eval(value))
    return version(tomllib.loads(data)[section]["version"])


def main() -> None:
    # SDK release tags are sdk-v<version>, distinct from unrelated tags. The
    # tag being built must not compare against itself.
    tags = git(
        "tag", "--merged", "HEAD", "--list", "sdk-v*", "--sort=-version:refname"
    ).splitlines()
    head = git("rev-parse", "HEAD")
    baseline = next(
        (tag for tag in tags if git("rev-list", "-n", "1", tag) != head), BOOTSTRAP
    )
    before = read_version(baseline, "pyproject.toml", "project")
    python = read_version(None, "pyproject.toml", "project")
    rust = read_version(None, "Cargo.toml", "package")
    runtime = read_version(None, "python/gdsfactory/_version.py", "runtime")
    if python != rust or python != runtime:
        raise ValueError(
            f"SDK version mismatch: Python {python}, Rust {rust}, runtime {runtime}"
        )
    if python < before:
        raise ValueError(f"SDK version {python} is older than baseline {before}")
    # Once a major is bumped, retain comparison for later PRs against the
    # earliest main commit of that major until a release tag supersedes it.
    base_ref = os.environ.get("GITHUB_BASE_REF") or "gdsfactory-next"
    if python[0] > before[0]:
        main_ref = f"origin/{base_ref}"
        main_version = read_version(main_ref, "pyproject.toml", "project")
        if main_version[0] == python[0]:
            commits = git(
                "rev-list", "--first-parent", "--reverse", main_ref
            ).splitlines()
            for commit in commits:
                try:
                    if (
                        read_version(commit, "pyproject.toml", "project")[0]
                        == python[0]
                    ):
                        baseline = commit
                        before = read_version(commit, "pyproject.toml", "project")
                        break
                except (subprocess.CalledProcessError, KeyError, ValueError):
                    continue
    check = python[0] == before[0]
    print(f"Baseline: {baseline} ({before}); SDK: {python}; compare APIs: {check}")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a") as stream:
            stream.write(f"baseline={baseline}\ncheck={str(check).lower()}\n")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
