#!/usr/bin/env python3
"""Smoke one wheel using the invoking Python and its native OS/architecture.

CLI: python scripts/smoke_wheel.py --wheel-dir dist --expected-version 10.0.0rc2
Run with actions/setup-python's Python on each target platform/version. This
stdlib-only host script creates a disposable venv, installs the exact wheel
and its runtime dependencies (network access may be needed), and never builds
or rewrites release artifacts. Success exits 0; any failed check exits nonzero.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV_TIMEOUT = 120
INSTALL_TIMEOUT = 600
CHECK_TIMEOUT = 120

# Arguments, rather than interpolation, keep paths and expected versions out of
# executable source. Explicit checks still run when PYTHONOPTIMIZE is set.
SMOKE_CODE = r"""
import importlib.metadata
import sys
from pathlib import Path

import gdsfactory as gf

expected, venv_arg = sys.argv[1:]
venv = Path(venv_arg).resolve()
if Path(sys.prefix).resolve() != venv or sys.prefix == sys.base_prefix:
    raise RuntimeError(f"Not running in the smoke venv: {sys.prefix}")
module_path = Path(gf.__file__).resolve()
if not module_path.is_relative_to(venv):
    raise RuntimeError(f"gdsfactory imported outside the smoke venv: {module_path}")
installed = importlib.metadata.version("gdsfactory")
if gf.__version__ != installed or installed != expected:
    raise RuntimeError(
        f"Version mismatch: module={gf.__version__!r}, metadata={installed!r}, "
        f"expected={expected!r}"
    )
component = gf.components.straight()
path = Path.cwd() / "straight.gds"
gf.write_gds([component], path)
if not path.is_file() or path.stat().st_size <= 6:
    raise RuntimeError("write_gds did not produce a nonempty GDS layout")
with path.open("rb") as stream:
    if stream.read(4) != b"\x00\x06\x00\x02":
        raise RuntimeError("write_gds output has no valid GDS HEADER record")
print(f"Wheel smoke passed: gdsfactory {installed} from {module_path}")
"""


def select_wheel(wheel_dir: Path) -> Path:
    """Fail closed unless the artifact directory contains exactly one wheel."""
    wheel_dir = Path(wheel_dir).resolve()
    if not wheel_dir.is_dir():
        raise ValueError(f"Wheel directory does not exist: {wheel_dir}")
    wheels = sorted(wheel_dir.glob("*.whl"))
    if len(wheels) != 1 or not wheels[0].is_file():
        raise ValueError(
            f"Expected exactly one wheel file in {wheel_dir}, found {len(wheels)}"
        )
    return wheels[0].resolve()


def venv_python(venv: Path, platform: str | None = None) -> Path:
    platform = os.name if platform is None else platform
    return venv / ("Scripts/python.exe" if platform == "nt" else "bin/python")


def isolated_environment() -> dict[str, str]:
    """Prevent host Python/pip settings from redirecting the wheel installation."""
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.upper().startswith(("PYTHON", "PIP_"))
        and key.upper() != "VIRTUAL_ENV"
    }
    # Also disable global/site pip configuration, not just environment overrides.
    env["PIP_CONFIG_FILE"] = os.devnull
    return env


def smoke_wheel(
    wheel_dir: Path, expected_version: str, root: Path | None = None
) -> None:
    """Install/check/smoke in a fresh venv, with all subprocesses time-bounded."""
    wheel = select_wheel(wheel_dir)
    if not expected_version or expected_version != expected_version.strip():
        raise ValueError(
            "Expected version must be a nonempty version without whitespace"
        )
    root = (ROOT if root is None else Path(root)).resolve()
    env = isolated_environment()
    with tempfile.TemporaryDirectory(prefix="gdsfactory-wheel-smoke-") as directory:
        work = Path(directory).resolve()
        if work.is_relative_to(root):
            raise ValueError(
                "Smoke temporary directory is inside the checkout; "
                "set TMPDIR/TEMP to a location outside it"
            )
        venv = work / "venv"
        python = str(venv_python(venv))
        steps = [
            ([sys.executable, "-I", "-m", "venv", str(venv)], VENV_TIMEOUT),
            (
                [
                    python,
                    "-I",
                    "-m",
                    "pip",
                    "--isolated",
                    "--disable-pip-version-check",
                    "--no-input",
                    "install",
                    "--only-binary=:all:",
                    str(wheel),
                ],
                INSTALL_TIMEOUT,
            ),
            ([python, "-I", "-m", "pip", "--isolated", "check"], CHECK_TIMEOUT),
            (
                [python, "-I", "-c", SMOKE_CODE, expected_version, str(venv)],
                CHECK_TIMEOUT,
            ),
        ]
        for command, timeout in steps:
            subprocess.run(command, cwd=work, env=env, check=True, timeout=timeout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", type=Path, default=Path("dist"))
    parser.add_argument("--expected-version", required=True)
    args = parser.parse_args(argv)
    try:
        smoke_wheel(args.wheel_dir, args.expected_version)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Wheel smoke failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
